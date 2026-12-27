"""Frame times and durations are seconds, with no beat assumption."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, slots=True)
class Audio:
    samples: Tensor
    sample_rate: int
    duration: float


@dataclass(frozen=True, slots=True)
class AcousticFeatures:
    mel: Tensor
    times: Tensor
    duration: float


@dataclass(frozen=True, slots=True)
class AudioBatch:
    mel: Tensor  # B,F,M
    times: Tensor  # B,F float64 frame centers
    mask: Tensor  # B,F True = valid audio
    durations: Tensor  # B

    @property
    def lengths(self):
        return self.mask.sum(1)
