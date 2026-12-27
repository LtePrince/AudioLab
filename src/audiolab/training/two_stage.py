"""Objectives on the planner's own grid and on the arranger's supplied clock."""

import torch
from torch import Tensor
from torch.nn import functional as F

from audiolab.config import LossConfig
from audiolab.model.two_stage import TwoStage
from audiolab.model.two_stage.arranger import history_features
from audiolab.types.models import AudioMemory, Plan
from audiolab.types.training import (
    ActionTargets,
    ArrangerBatch,
    JointBatch,
    LossOutput,
    OnsetTargets,
    PlannerBatch,
)

type Stats = dict[str, tuple[Tensor, Tensor]]


def configure(model: TwoStage, config: LossConfig, freeze_encoder: bool = False) -> None:
    if config.stage not in {"planner", "arranger", "joint"}:
        raise ValueError("Unknown two-stage task")
    model.encoder.requires_grad_(not freeze_encoder and config.stage != "arranger")
    model.planner.requires_grad_(config.stage != "arranger")
    model.arranger.requires_grad_(config.stage != "planner")


def _reduce(values: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    return values.masked_fill(~mask, 0).sum(), mask.sum()


def planner_terms(plan: Plan, onsets: OnsetTargets, step: float) -> Stats:
    """Normalize sparse positive and negative focal terms independently."""
    labels = torch.full_like(plan.logits, -1, dtype=torch.float32)
    rows, indices = onsets.valid.nonzero(as_tuple=True)
    real = onsets.times[rows, indices] / step
    cells = real.floor().long()
    if ((rows[1:] == rows[:-1]) & (cells[1:] == cells[:-1])).any():
        raise ValueError("Distinct onsets occupy one cell. Reduce grid_seconds.")
    if (cells < 0).any() or (cells >= labels.size(1)).any() or not plan.valid[rows, cells].all():
        raise ValueError("Target onset outside recording")
    labels[rows, cells] = (real - cells).float()
    present = labels >= 0
    logits = plan.logits.float()
    positive = F.softplus(-logits) * torch.sigmoid(-logits).square()
    negative = F.softplus(logits) * torch.sigmoid(logits).square()
    delta = F.smooth_l1_loss(plan.offsets.float(), labels, beta=0.2, reduction="none")
    return {
        "onset_positive": _reduce(positive, present),
        "onset_negative": _reduce(negative, plan.valid & ~present),
        "offset": _reduce(delta, present),
    }


def arranger_terms(
    model: TwoStage, memory: AudioMemory, durations: Tensor, targets: ActionTargets
) -> Stats:
    if targets.times.size(1) == 0:
        # A completely silent batch contributes no action supervision.
        empty = model.arranger.readout.weight.sum() * 0
        return {key: (empty, targets.valid.sum()) for key in ("action", "repeat", "hold")}
    counts, lengths = targets.counts, targets.lengths
    times = torch.where(targets.valid, targets.times, durations[:, None])
    cues = model.arranger.cues(memory, times, durations)
    history = history_features(counts, lengths)
    shifted = F.pad(history[:, :-1], (0, 0, 1, 0))
    pred = model.arranger.teacher(cues, shifted)
    supervised = targets.supervised & targets.valid
    action = F.binary_cross_entropy_with_logits(
        pred.present.float(), (counts > 0).float(), reduction="none"
    )
    # Presence covers the first action. Only non-holds can repeat on a lane.
    extras = (counts[..., :3] - 1).clamp_min(0)
    repeat = F.poisson_nll_loss(pred.log_extra.float(), extras, reduction="none")
    duration = F.smooth_l1_loss(
        pred.log_length.float(), lengths.clamp_min(1e-9).log(), reduction="none"
    )
    return {
        "action": _reduce(action.mean((-1, -2)), supervised),
        "repeat": _reduce(repeat, (counts[..., :3] > 0) & supervised[..., None, None]),
        "hold": _reduce(duration, (lengths > 0) & supervised[..., None]),
    }


def loss(
    model: TwoStage, batch: PlannerBatch | ArrangerBatch | JointBatch, config: LossConfig
) -> LossOutput:
    expected = {"planner": PlannerBatch, "arranger": ArrangerBatch, "joint": JointBatch}
    if config.stage not in expected or not isinstance(batch, expected[config.stage]):
        raise TypeError("Batch type does not match two-stage objective")
    memory = model.encode(batch.audio)
    stats = {}
    if isinstance(batch, (PlannerBatch, JointBatch)):
        plan = model.planner(memory, batch.audio.durations)
        stats.update(planner_terms(plan, batch.onsets, model.planner.step))
    if isinstance(batch, (ArrangerBatch, JointBatch)):
        stats.update(arranger_terms(model, memory, batch.audio.durations, batch.actions))
    total = torch.stack([num / den.clamp_min(1) for num, den in stats.values()]).sum()
    return LossOutput(total, stats)
