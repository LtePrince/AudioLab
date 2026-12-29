"""Teacher-forced next-event statistics with the exact AR training objective."""

from collections import Counter
from math import isfinite
from typing import TYPE_CHECKING

from audiolab.config.evaluation import EvaluationConfig
from audiolab.types.datasets import Track

from .audio_ablation import ConditionedExtractor

if TYPE_CHECKING:
    from audiolab.runtime.predict import Predictor
    from audiolab.types.training import EventARBatch


def supports_teacher(predictor_or_stage: "Predictor | str") -> bool:
    stage = (
        predictor_or_stage
        if isinstance(predictor_or_stage, str)
        else predictor_or_stage.item["stage"]
    )
    return stage == "ar"


def evaluate_teacher(
    predictor: "Predictor",
    track: Track,
    *,
    condition: str = "matched",
    other: Track | None = None,
    config: EvaluationConfig,
) -> dict:
    """Use unperturbed reference prefixes, even when scoring the training split."""
    if not supports_teacher(predictor):
        raise ValueError("Teacher forcing diagnostics require an AR checkpoint")
    if predictor.model.training:
        raise ValueError("Teacher forcing diagnostics require eval mode")

    import torch

    from audiolab.runtime.device import to_device
    from audiolab.training.data.collator import EventARCollator
    from audiolab.training.data.dataset import EventARDataset

    extractor = ConditionedExtractor(predictor.extractor, track, config, condition, other)
    data = EventARDataset((track,), extractor, tokenizer=predictor.tokenizer)
    collate = EventARCollator(
        predictor.tokenizer.bos, requires_difficulty=predictor.recipe.model.requires_difficulty
    )
    with torch.inference_mode():
        batch = collate([data[0]])
        return _evaluate_batch(predictor, to_device(batch, predictor.device))


def _evaluate_batch(predictor: "Predictor", batch: "EventARBatch") -> dict:
    from torch.nn.functional import pad

    from audiolab.training.e2e_ar import loss

    # Observe the same forward pass that computes NLL, EOS, OOV and skip risk.
    model = predictor.model
    captured = []
    handle = model.register_forward_hook(lambda _m, _args, output: captured.append(output))
    try:
        objective = loss(model, batch, predictor.recipe.loss)
    finally:
        handle.remove()
    [(gaps, log_probs)] = captured
    ids, known = batch.event_ids[0], batch.known[0]
    top = log_probs[0, :-1].topk(min(5, log_probs.size(-1)), dim=-1).indices
    row = {
        "step_loss": float(objective.loss),
        "known": int(known.sum()),
        "top1": int(((top[:, 0] == ids) & known).sum()),
        "top5": int(((top == ids[:, None]).any(-1) & known).sum()),
        "early_eos": int((top[:, 0] == model.eos).sum()),
        "eos_hits": int(log_probs[0, -1].argmax() == model.eos),
    }
    for key, (numerator, denominator) in objective.stats.items():
        row[key] = float(numerator)
        row[f"n_{key}"] = int(denominator)

    clock = pad(batch.event_times, (1, 0))
    remaining = batch.audio.durations[:, None] - clock
    gap = pad(clock.diff(), (0, 1))
    # Exclude EOS and an optional origin event from both mass and denominator.
    # Keep these two radii fixed for comparability with the epoch-400 study.
    for ms in (25, 50):
        radius = ms / 1000
        mass = gaps.cdf(gap + radius, remaining) - gaps.cdf(gap - radius, remaining)
        row[f"time{ms}"] = float(mass.masked_fill(gap <= 0, 0).sum())
    if not all(isfinite(x) for x in row.values()):
        raise ValueError("Non-finite teacher forcing statistics")
    return row


def summarize_teacher(rows: dict[str, dict]) -> dict:
    """Pool per-label numerators and denominators. Only step_loss is per chart."""
    if not rows:
        return {}
    total = Counter()
    for row in rows.values():
        # Density log losses can be negative. Counter addition would discard them.
        total.update(row)

    def ratio(key, denominator):
        return total[key] / total[denominator] if total[denominator] else None

    result = {
        key: ratio(key, f"n_{key}")
        for key in ("time", "event", "eos", "oov", "overshoot", "skip")
        if f"n_{key}" in total
    }
    result.update(
        step_loss=total["step_loss"] / len(rows),
        known=int(total["known"]),
        all_tokens=int(total["n_oov"]),
        examples=len(rows),
        eos_hits=int(total["eos_hits"]),
        eos_accuracy=ratio("eos_hits", "n_eos"),
        early_eos_argmax=int(total["early_eos"]),
        top1=ratio("top1", "known"),
        top5=ratio("top5", "known"),
        time25=ratio("time25", "n_time"),
        time50=ratio("time50", "n_time"),
    )
    return result
