"""Resample audio and scale all timestamps to its actual, sample-rounded duration."""

from dataclasses import dataclass
from math import isfinite
from random import Random

from torch.nn.functional import interpolate

from audiolab.types.charts import Chart, scale_chart
from audiolab.types.models import Audio


@dataclass(frozen=True, slots=True)
class RandomSpeed:
    low: float
    high: float

    def __post_init__(self):
        if not (0 < self.low <= self.high and isfinite(self.high)):
            raise ValueError("Expected a finite positive playback speed range")

    def output_duration(self, duration: float, sample_rate: int, *, key: str) -> float:
        speed = Random(key).uniform(self.low, self.high)
        if speed == 1:
            return duration
        return max(1, round(duration * sample_rate / speed)) / sample_rate

    def __call__(self, audio: Audio, chart: Chart, *, key: str) -> tuple[Audio, Chart]:
        duration = self.output_duration(audio.duration, audio.sample_rate, key=key)
        if duration == audio.duration:
            return audio, chart
        samples = interpolate(
            audio.samples[None, None, :],
            size=round(duration * audio.sample_rate),
            mode="linear",
            align_corners=False,
        )[0, 0]
        return Audio(samples, audio.sample_rate, duration), scale_chart(chart, duration)
