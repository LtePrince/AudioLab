"""Paired transforms use the same deterministic key for sampling and batch planning."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from audiolab.types.charts import Chart
from audiolab.types.models import Audio


class PairTransform(Protocol):
    def __call__(self, audio: Audio, chart: Chart, *, key: str) -> tuple[Audio, Chart]: ...

    def output_duration(self, duration: float, sample_rate: int, *, key: str) -> float:
        """Predict the transformed clock without decoding the track."""
        ...


@dataclass(frozen=True, slots=True)
class Compose:
    transforms: Sequence[PairTransform]

    def _steps(self, key: str):
        # Preserve the single-transform seed and isolate each subsequent random stream.
        for i, transform in enumerate(self.transforms):
            yield transform, key if i == 0 else f"{key}/{i}"

    def __call__(self, audio: Audio, chart: Chart, *, key: str) -> tuple[Audio, Chart]:
        for transform, step_key in self._steps(key):
            audio, chart = transform(audio, chart, key=step_key)
        return audio, chart

    def output_duration(self, duration: float, sample_rate: int, *, key: str) -> float:
        for transform, step_key in self._steps(key):
            duration = transform.output_duration(duration, sample_rate, key=step_key)
        return duration
