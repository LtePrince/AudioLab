"""Teacher forcing with a final EOS target per sequence and time labels for chart events."""

import torch
from torch import Tensor
from torch.nn import functional as F

from audiolab.config import LossConfig
from audiolab.model.distributions import GapDistribution
from audiolab.model.e2e_ar import EventAR
from audiolab.types.datasets import Track
from audiolab.types.training import EventARBatch, LossOutput

from .data.difficulty import difficulty_stats


def configure(model: EventAR, config: LossConfig, freeze_encoder: bool = False) -> None:
    if config.stage != "ar":
        raise ValueError("Expected the ar training stage")
    model.encoder.requires_grad_(not freeze_encoder)


def fit_difficulty(model: EventAR, train: tuple[Track, ...]) -> None:
    embedding = model.decoder.difficulty
    if embedding is not None:
        mean, std = difficulty_stats(train)
        embedding.mean.fill_(mean)
        embedding.std.fill_(std)


def history_clock(batch: EventARBatch, noise: float) -> Tensor:
    """Perturb only the observed prefix, never truncate it to a future reference."""
    times = batch.event_times
    if noise:
        moved = times + torch.randn_like(times) * noise
        moved = torch.where(times > 0, moved, times)
        margin = torch.arange(times.size(1), device=times.device, dtype=times.dtype) * 1e-9
        times = (moved.clamp_min(0) - margin).cummax(1).values + margin
        times = times.minimum(batch.audio.durations[:, None])
    return F.pad(times, (1, 0))


def skip_risk(
    gaps: GapDistribution,
    eos_probability: Tensor,
    batch: EventARBatch,
    history: Tensor,
    remaining: Tensor,
    config: LossConfig,
) -> Tensor:
    """Expected skipped attacks within a finite lookahead, including premature EOS."""
    attacks = batch.valid & batch.has_attack
    indices = attacks.long().cumsum(1)
    # Pack each row's attack times to the left. Use infinity as a missing sentinel.
    moments = batch.event_times.masked_fill(~attacks, torch.inf).sort(dim=1).values
    moments = F.pad(moments, (0, 1), value=torch.inf)
    before = F.pad(indices, (1, 0))
    stop = eos_probability.masked_fill(~batch.can_stop, 0)
    continuing = 1 - stop
    risk = torch.zeros_like(history)
    for i in range(min(config.lookahead, history.size(1) - 1)):
        point = moments.gather(1, (before + i).clamp_max(moments.size(1) - 1))
        absent = point.isinf()
        limit = (point - history + config.skip_tolerance).masked_fill(absent, 1.0)
        tail = 1 - gaps.cdf(limit, remaining)
        risk = risk + (stop + continuing * tail).masked_fill(absent, 0.0)
    return risk


def _reduce(values: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    return values.masked_fill(~mask, 0).sum(), mask.sum()


def loss(model: EventAR, batch: EventARBatch, config: LossConfig) -> LossOutput:
    if not isinstance(batch, EventARBatch):
        raise TypeError("AR requires an EventARBatch")
    # Each sequence predicts its EOS after its last event, including an empty chart.
    history = F.pad(batch.event_ids, (1, 0), value=model.bos)
    clock = history_clock(batch, config.history_noise if model.training else 0.0)
    targets = F.pad(batch.event_times, (0, 1))
    event = F.pad(batch.valid, (0, 1))
    position = torch.arange(history.size(1), device=history.device)
    end = position[None] == batch.valid.sum(1, keepdim=True)
    difficulty = batch.difficulty if model.config.requires_difficulty else None
    gaps, log_probs = model(batch.audio, history, clock, targets, difficulty=difficulty)
    gap = targets - clock
    positive = event & (gap > 0)
    # A reference at the origin still labels an action. Only noisy history can
    # reach or pass a later event, in which case both labels are unusable.
    overshot = event & (gap <= 0) & (targets > 0)
    remaining = (batch.audio.durations[:, None] - clock).masked_fill(~positive, 1.0)
    time = -gaps.log_prob(gap.masked_fill(~positive, 1.0), remaining)
    known = F.pad(batch.known, (0, 1))
    classify = (event & ~overshot & known) | end
    labels = F.pad(batch.event_ids, (0, 1)).masked_fill(end, model.eos)
    labels = labels.masked_fill(~classify, -100)
    event_loss = F.nll_loss(log_probs.transpose(1, 2), labels, reduction="none")
    stats = {
        "time": _reduce(time, positive),
        "event": _reduce(event_loss, classify),
    }
    total = sum(num / den.clamp_min(1) for num, den in stats.values())
    if config.skip_weight:
        risk = skip_risk(gaps, log_probs[..., model.eos].exp(), batch, clock, remaining, config)
        numerator, denominator = _reduce(risk, positive)
        stats["skip"] = numerator, denominator
        total = total + config.skip_weight * numerator / denominator.clamp_min(1)
    # Report the EOS subset of event NLL without charging a second stop loss.
    stats["eos"] = _reduce(event_loss, end)
    stats["oov"] = _reduce((~known).float(), event)
    stats["overshoot"] = _reduce(overshot.float(), event)
    return LossOutput(total, stats)
