"""Continuous horizontal note positions at contact time."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FreeXNote:
    time: float
    x: float
    kind: str
    end: float | None
    line: int
    side: str
    index: int


@dataclass(frozen=True, slots=True)
class FreeXChart:
    duration: float
    notes: tuple[FreeXNote, ...]
