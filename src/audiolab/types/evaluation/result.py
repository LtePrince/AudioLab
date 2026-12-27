"""Scalar columns are aggregated. Structured observations stay with their song."""

from dataclasses import dataclass, field

type Row = dict[str, float | int | None]


@dataclass(frozen=True, slots=True)
class MetricResult:
    values: Row
    details: dict = field(default_factory=dict)
