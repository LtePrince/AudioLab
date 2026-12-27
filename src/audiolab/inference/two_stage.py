"""Free planning and optional conditional arrangement on a supplied clock."""

from bisect import bisect_left

import torch
from torch import Tensor

from audiolab.config import DecodeConfig
from audiolab.model.two_stage import TwoStage
from audiolab.model.two_stage.arranger import history_features
from audiolab.types.charts import Chart, Note, from_notes
from audiolab.types.models import Arrangement, AudioBatch, AudioMemory, Plan
from audiolab.utils.constants import NOTE_KINDS


def detect(plan: Plan, step: float, duration: float, config: DecodeConfig) -> tuple[float, ...]:
    """Score-ordered non-maximum suppression on decoded times, independent of frame rate."""
    scores = plan.logits[0].float().sigmoid()
    if not torch.isfinite(scores).all() or not torch.isfinite(plan.offsets[0]).all():
        raise RuntimeError("Non-finite planner predictions")
    chosen = torch.where(plan.valid[0] & (scores >= config.onset_threshold))[0]
    times = ((chosen.double() + plan.offsets[0, chosen]) * step).clamp_max(duration)
    candidates = zip(scores[chosen].tolist(), times.tolist(), strict=True)
    accepted = []
    for _, t in sorted(candidates, key=lambda pair: -pair[0]):
        pos = bisect_left(accepted, t)
        neighbors = accepted[max(0, pos - 1) : pos + 1]
        if any(t == s or abs(t - s) + 1e-12 < config.min_gap for s in neighbors):
            continue
        accepted.insert(pos, t)
        if len(accepted) > config.max_events:
            raise RuntimeError("Too many planned onsets for max_events")
    return tuple(accepted)


def _select(
    pred: Arrangement,
    t: Tensor,
    duration: Tensor,
    held_until: Tensor,
    config: DecodeConfig,
    rng: torch.Generator,
) -> tuple[Tensor, Tensor]:
    probabilities = pred.present[0, 0].float()
    available = (t >= held_until) & (t < duration)
    legal = probabilities.clone()
    legal[:, 3].masked_fill_(~available, -torch.inf)
    rates = pred.log_extra[0, 0].float().exp()
    if config.sample:
        hits = torch.rand(legal.shape, device=legal.device, generator=rng) < torch.sigmoid(
            legal / config.temperature
        )
        extra = torch.poisson(rates, generator=rng)
    else:
        hits = legal.sigmoid() >= config.action_threshold
        hits[:, 3] &= available
        extra = rates.round()
    # A supplied onset must have at least one contact.
    best = torch.zeros_like(legal).flatten().scatter_(0, legal.flatten().argmax(), 1.0)
    counts = torch.where(hits.any(), hits.float(), best.view_as(legal))
    counts[:, :3] *= 1 + extra
    ends = (t + pred.log_length[0, 0].double().exp().clamp_min(1e-6)).minimum(duration)
    return counts, torch.where(counts[:, 3] > 0, ends, held_until)


def arrange(
    model: TwoStage,
    memory: AudioMemory,
    onsets: tuple[float, ...],
    durations: Tensor,
    config: DecodeConfig,
) -> Chart:
    duration = float(durations[0])
    if len(onsets) > config.max_events or any(
        not 0 <= t <= duration or (i and onsets[i - 1] >= t) for i, t in enumerate(onsets)
    ):
        raise ValueError(
            "Expected increasing conditional onsets in the recording and within max_events"
        )
    if not onsets:
        return Chart(duration, ())
    times = torch.tensor([onsets], dtype=torch.float64, device=durations.device)
    cues = model.arranger.cues(memory, times, durations)
    rng = torch.Generator(device=cues.device).manual_seed(config.seed)
    busy = times.new_zeros(4)
    previous = cues.new_zeros(1, 1, 20)
    cache = None
    rows = []
    for i, t in enumerate(times[0]):
        if i % model.arranger.context == 0:
            cache = None
        output, cache = model.arranger(cues[:, i : i + 1], previous, cache)
        counts, busy = _select(output, t, durations[0], busy, config, rng)
        lengths = torch.where(counts[:, 3] > 0, busy - t, 0.0).float()
        previous = history_features(counts, lengths).reshape(1, 1, -1)
        rows.append(torch.cat((counts.double(), busy[:, None]), -1))
    raw = torch.stack(rows).cpu()
    if not torch.isfinite(raw).all() or raw[:, :, :4].sum() > 16 * config.max_events:
        raise RuntimeError("Invalid or excessive simultaneous action counts")
    notes = []
    for t, actions in zip(onsets, raw.tolist(), strict=True):
        for lane, values in enumerate(actions):
            for kind, count in zip(NOTE_KINDS, values[:4], strict=True):
                notes.extend(
                    Note(t, lane, kind, values[4] if kind == "hold" else None)
                    for _ in range(int(count))
                )
    return from_notes(notes, duration)


def _check(model: TwoStage, audio: AudioBatch) -> None:
    if model.training or len(audio.mel) != 1:
        raise ValueError("Inference expects one recording in eval mode")


@torch.inference_mode()
def predict_onsets(model: TwoStage, audio: AudioBatch, config: DecodeConfig) -> tuple[float, ...]:
    _check(model, audio)
    _, plan = model(audio)
    return detect(plan, model.planner.step, float(audio.durations[0]), config)


@torch.inference_mode()
def generate(
    model: TwoStage,
    audio: AudioBatch,
    config: DecodeConfig,
    *,
    onsets: tuple[float, ...] | None = None,
) -> Chart:
    _check(model, audio)
    memory = model.encode(audio)
    if onsets is None:
        plan = model.planner(memory, audio.durations)
        onsets = detect(plan, model.planner.step, float(audio.durations[0]), config)
    return arrange(model, memory, onsets, audio.durations, config)
