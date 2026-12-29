"""Supervision belongs to individual tasks. Only audio is shared."""

from dataclasses import dataclass

from torch import Tensor

from audiolab.types.models import AudioBatch


@dataclass(frozen=True, slots=True)
class OnsetTargets:
    times: Tensor
    valid: Tensor


@dataclass(frozen=True, slots=True)
class ActionTargets:
    times: Tensor
    valid: Tensor
    counts: Tensor  # B,T,4 lanes,4 attacks
    lengths: Tensor  # B,T,4 lanes
    supervised: Tensor  # valid cues with a matched target


@dataclass(frozen=True, slots=True)
class PlannerBatch:
    audio: AudioBatch
    onsets: OnsetTargets


@dataclass(frozen=True, slots=True)
class ArrangerBatch:
    audio: AudioBatch
    actions: ActionTargets


@dataclass(frozen=True, slots=True)
class JointBatch:
    audio: AudioBatch
    onsets: OnsetTargets
    actions: ActionTargets


@dataclass(frozen=True, slots=True)
class EventARBatch:
    audio: AudioBatch
    event_ids: Tensor
    event_times: Tensor
    valid: Tensor
    known: Tensor
    has_attack: Tensor
    can_stop: Tensor  # B,N+1 prefix boundaries, including final boundary
    difficulty: Tensor | None = None  # B, one original rating per chart


@dataclass(frozen=True, slots=True)
class LossOutput:
    loss: Tensor
    stats: dict[str, tuple[Tensor, Tensor]]  # (sum, number of contributing labels) per term
