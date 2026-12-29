from dataclasses import dataclass

from torch import Tensor

from audiolab.types.models import AcousticFeatures


@dataclass(frozen=True, slots=True)
class AudioSample:
    audio: AcousticFeatures


@dataclass(frozen=True, slots=True)
class PlannerSample(AudioSample):
    onsets: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ArrangerSample(PlannerSample):
    cues: tuple[float, ...]
    counts: Tensor
    lengths: Tensor
    supervised: Tensor


@dataclass(frozen=True, slots=True)
class EventARSample(AudioSample):
    event_ids: tuple[int, ...]
    event_times: tuple[float, ...]
    known: tuple[bool, ...]
    has_attack: tuple[bool, ...]
    can_stop: tuple[bool, ...]
    difficulty: float | None = None
