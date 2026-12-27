"""A paired evaluation on one clock, with optional model observations."""

from dataclasses import dataclass, field
from math import isfinite

from audiolab.types.charts import Chart


@dataclass(frozen=True, slots=True)
class GenerationTrace:
    termination_reason: str
    generated_events: int
    eos_time: float | None = None
    constrained_steps: int = 0
    forced_release_count: int = 0
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class EvaluationSample:
    reference: Chart
    prediction: Chart
    track_id: str = ""
    trace: GenerationTrace | None = None
    bpm: float | None = None
    beat_zero: float | None = None
    controls: dict[str, Chart] = field(default_factory=dict)
    teacher: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        for chart in (self.prediction, *self.controls.values()):
            if abs(self.reference.duration - chart.duration) > 1e-6:
                raise ValueError("Scoring requires equal recording durations")
        if self.bpm is not None and (not isfinite(self.bpm) or self.bpm <= 0):
            raise ValueError("Expected a positive BPM")
        if self.beat_zero is not None and not isfinite(self.beat_zero):
            raise ValueError("Expected a finite beat origin")
