"""Scoring and diagnostic protocols. Generation policy lives in DecodeConfig."""

import json
import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

DIMENSIONS = ("audio", "rhythm", "arrangement", "stability", "completeness")
CONDITIONS = ("matched", "silence", "mismatched", "shifted", "masked")
PROFILES = ("standard", "diagnostic", "full")


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    strict_ms: int = 25
    tolerance_ms: int = 50
    dense_ms: int = 125
    rest_ms: int = 1000
    extra_ms: tuple[int, ...] = (100,)
    shift_trials: int = 64
    window_events: int = 64
    window_stride: int = 16
    repeat_lengths: tuple[int, ...] = (8, 16, 32, 64, 100)
    ngram_sizes: tuple[int, ...] = (2, 3, 4, 8)
    tail_seconds: float = 10
    gap_seconds: float = 10
    hold_duration_seconds: tuple[int, ...] = (10, 20, 30)
    segment_seconds: float = 10
    audio_shift_seconds: float = 1.0
    mask_fraction: float = 0.2
    profile: str = "standard"
    seeds: tuple[int, ...] = ()
    conditions: tuple[str, ...] = ("matched",)
    audio_limit: int | None = None
    teacher_forcing: bool = True
    dimensions: tuple[str, ...] = DIMENSIONS

    def __post_init__(self):
        for key in (
            "extra_ms",
            "repeat_lengths",
            "ngram_sizes",
            "hold_duration_seconds",
            "seeds",
            "conditions",
            "dimensions",
        ):
            values = getattr(self, key)
            if (
                not isinstance(values, (tuple, list))
                or any(
                    type(value) is not (str if key in ("conditions", "dimensions") else int)
                    for value in values
                )
                or len(values) != len(set(values))
            ):
                raise ValueError(f"Invalid or duplicate {key}")
            object.__setattr__(self, key, tuple(values))
        positive = (
            self.strict_ms,
            self.tolerance_ms,
            self.dense_ms,
            self.rest_ms,
            self.shift_trials,
            self.window_events,
            self.window_stride,
            *self.extra_ms,
            *self.repeat_lengths,
            *self.ngram_sizes,
            *self.hold_duration_seconds,
        )
        if any(type(v) is not int or v <= 0 for v in positive):
            raise ValueError("Windows and counts must be positive integers")
        if self.strict_ms >= self.tolerance_ms or self.rest_ms <= self.dense_ms:
            raise ValueError("Require strict_ms < tolerance_ms and dense_ms < rest_ms")
        if set(self.extra_ms) & {self.strict_ms, self.tolerance_ms}:
            raise ValueError("Duplicate scoring windows")
        if self.window_stride > self.window_events:
            raise ValueError("Window stride exceeds window length")
        times = (self.tail_seconds, self.gap_seconds, self.segment_seconds)
        if any(
            type(v) not in (int, float) or not math.isfinite(v)
            for v in (*times, self.audio_shift_seconds, self.mask_fraction)
        ):
            raise ValueError("Expected finite evaluation parameters")
        if min(times) <= 0 or not self.audio_shift_seconds or not 0 < self.mask_fraction < 1:
            raise ValueError("Invalid duration, shift or mask fraction")
        if self.profile not in PROFILES or any(not 0 <= seed < 2**63 for seed in self.seeds):
            raise ValueError("Invalid benchmark profile or seeds")
        if self.audio_limit is not None and (
            type(self.audio_limit) is not int or self.audio_limit < 1
        ):
            raise ValueError("audio_limit must be a positive integer")
        if type(self.teacher_forcing) is not bool:
            raise ValueError("teacher_forcing must be boolean")
        if not self.dimensions or set(self.dimensions) - set(DIMENSIONS):
            raise ValueError("Unknown or empty evaluation dimensions")
        if self.conditions[:1] != ("matched",) or set(self.conditions) - set(CONDITIONS):
            raise ValueError("Audio conditions must start with matched and use known controls")
        if self.dimensions == ("audio",) and len(self.conditions) == 1:
            raise ValueError("Audio-only scoring requires a paired condition")
        if len(self.conditions) > 1 and "audio" not in self.dimensions:
            raise ValueError("Audio controls require the audio dimension")

    def as_dict(self):
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: Path):
        with Path(path).open("rb") as stream:
            doc = tomllib.load(stream)
        if set(doc) != {"evaluation"}:
            raise ValueError("Expected an [evaluation] table only")
        try:
            return cls(**doc["evaluation"])
        except TypeError as exc:
            raise ValueError(f"Invalid evaluation option: {exc}") from exc

    @classmethod
    def preset(cls, name: str, directory: Path = Path("configs/evaluation")):
        if name not in PROFILES:
            raise ValueError("Unknown benchmark profile")
        config = cls.load(directory / f"{name}.toml")
        if name != config.profile:
            raise ValueError("Profile name does not match the requested protocol")
        return config
