"""Paired interventions on waveforms, before the frozen frontend.

Keep the original clock for every condition. A positive shift delays the music.
Crop or zero-pad a different recording instead of stretching its tempo.
"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from audiolab.config.evaluation import EvaluationConfig
from audiolab.types.datasets import Track
from audiolab.utils.datasets import verify_audio

if TYPE_CHECKING:
    from audiolab.model.frontend import LogMelExtractor
    from audiolab.types.models import AcousticFeatures, Audio


def mask_bounds(duration: float, fraction: float) -> tuple[float, float]:
    """The same half-open central interval is used for muting and local scoring."""
    return duration * (1 - fraction) / 2, duration * (1 + fraction) / 2


def condition_audio(
    audio: "Audio",
    condition: str,
    *,
    config: EvaluationConfig,
    other: "Audio | None" = None,
) -> "Audio":
    if condition == "matched":
        return audio
    x = audio.samples
    n = len(x)
    y = x.new_zeros(n)
    if condition == "mismatched":
        if other is None or other.sample_rate != audio.sample_rate:
            raise ValueError("Mismatched evaluation requires a second recording at the same rate")
        count = min(n, len(other.samples))
        y[:count] = other.samples[:count]
    elif condition == "shifted":
        offset = round(config.audio_shift_seconds * audio.sample_rate)
        if 0 < offset < n:
            y[offset:] = x[:-offset]
        elif -n < offset < 0:
            y[:offset] = x[-offset:]
        elif offset == 0:
            raise ValueError("Audio shift is smaller than one sample")
    elif condition == "masked":
        lo, hi = mask_bounds(audio.duration, config.mask_fraction)
        y.copy_(x)
        y[round(lo * audio.sample_rate) : round(hi * audio.sample_rate)] = 0
    elif condition != "silence":
        raise ValueError(f"Unknown audio condition: {condition}")
    return replace(audio, samples=y)


def _read(track: Track, sample_rate: int) -> "Audio":
    from audiolab.model.frontend import read_audio

    verify_audio(track)
    audio = read_audio(track.audio, sample_rate)
    if abs(track.duration - audio.duration) > 1e-6:
        raise ValueError(f"Wrong recording duration: {track.id}")
    return audio


@dataclass(frozen=True, slots=True)
class ConditionedExtractor:
    """A feature extractor shared by the AR dataset and free generation."""

    extractor: "LogMelExtractor"
    track: Track
    config: EvaluationConfig
    condition: str = "matched"
    other: Track | None = None

    @property
    def sample_rate(self) -> int:
        return self.extractor.sample_rate

    def frame_count(self, duration: float) -> int:
        return self.extractor.frame_count(duration)

    def __call__(self, audio: "Audio") -> "AcousticFeatures":
        replacement = None
        if self.condition == "mismatched":
            other = self.other
            if (
                other is None
                or other.split != self.track.split
                or other.id == self.track.id
                or other.recording == self.track.recording
                or other.audio_hash == self.track.audio_hash
            ):
                raise ValueError("Choose a different recording from the same split")
            replacement = _read(other, self.sample_rate)
        return self.extractor(
            condition_audio(audio, self.condition, config=self.config, other=replacement)
        )

    def features(self) -> "AcousticFeatures":
        return self(_read(self.track, self.sample_rate))
