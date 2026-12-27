"""Scoring windows in milliseconds. Independent of the generation thresholds."""

import tomllib
from dataclasses import astuple, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    strict_ms: int = 25
    tolerance_ms: int = 50
    dense_ms: int = 125
    rest_ms: int = 1000

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in astuple(self)):
            raise ValueError("Evaluation windows must be positive integer milliseconds")
        if self.strict_ms >= self.tolerance_ms or self.rest_ms <= self.dense_ms:
            raise ValueError("Require strict_ms < tolerance_ms and dense_ms < rest_ms")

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
