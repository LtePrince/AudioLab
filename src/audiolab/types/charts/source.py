"""Original notes at contact time, with their judge line and source position."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

from ._validation import _check_note, _positive_time


@dataclass(frozen=True, slots=True)
class SourceNote:
    time: float
    kind: str
    end: float | None
    hit_x: float
    line: int
    side: str
    index: int
    position: float

    def __post_init__(self):
        _check_note(self.kind, self.time, self.end)
        if not isfinite(self.hit_x) or not isfinite(self.position):
            raise ValueError("invalid source position")


@dataclass(frozen=True, slots=True)
class SourceChart:
    duration: float
    notes: tuple[SourceNote, ...]

    def __post_init__(self):
        _positive_time(self.duration, zero=False)
        if any((n.end or n.time) > self.duration for n in self.notes):
            raise ValueError("notes extend past the end of the recording")


@dataclass(frozen=True, slots=True)
class PhigrosChart(SourceChart):
    """PGR notes in file order, with the original clock for every judge line."""

    format_version: int
    offset: float
    line_bpms: tuple[float, ...]

    @property
    def main_bpm(self) -> float:
        """Choose one output clock by note count, breaking ties in judge-line order."""
        counts = Counter({bpm: 0 for bpm in self.line_bpms})

        for note in self.notes:
            counts[self.line_bpms[note.line]] += 1

        return max(counts, key=counts.get, default=120.0)
