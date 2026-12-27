"""Four-lane notes, projection decisions and conversion to synchronized events."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

from audiolab.utils.constants import NOTE_KINDS

from ._validation import _check_lane, _check_note, _positive_time
from .events import Action, Chart, Event


@dataclass(frozen=True, slots=True)
class Note:
    time: float
    lane: int
    kind: str
    end: float | None = None

    def __post_init__(self):
        _check_lane(self.lane)
        _check_note(self.kind, self.time, self.end)


def _note_order(note: Note) -> tuple[float, int, int]:
    return note.time, note.lane, NOTE_KINDS.index(note.kind)


@dataclass(frozen=True, slots=True)
class FourKeyChart:
    """Physical four-lane notes. Each hold occupies one interval [time, end)."""

    duration: float
    notes: tuple[Note, ...]
    bpm: float = 120.0

    def __post_init__(self):
        _positive_time(self.duration, zero=False)
        if not isfinite(self.bpm) or self.bpm <= 0:
            raise ValueError("expected positive BPM")

        notes = tuple(sorted(self.notes, key=_note_order))
        hold_ends = [0.0] * 4

        for note in notes:
            if note.time > self.duration:
                raise ValueError("note starts past the end of the recording")

            if note.end is None:
                continue

            if note.end > self.duration:
                raise ValueError("hold ends past the end of the recording")

            if note.time < hold_ends[note.lane]:
                raise ValueError("overlapping holds on one lane")

            hold_ends[note.lane] = note.end

        object.__setattr__(self, "notes", notes)

    def to_event_chart(self) -> Chart:
        """Group notes at the same time and split holds only when events are requested."""
        return from_notes(self.notes, self.duration)


class ProjectionResult(NamedTuple):
    chart: FourKeyChart
    decisions: list[dict]
    conflicts: list[dict]


def from_notes(notes: Iterable[Note], duration: float) -> Chart:
    grouped = defaultdict(list)
    for note in notes:
        if note.kind == "hold":
            grouped[note.time].append(Action(note.lane, "hold_begin"))
            grouped[note.end].append(Action(note.lane, "hold_end"))
        else:
            grouped[note.time].append(Action(note.lane, note.kind))
    return Chart(duration, tuple(Event(t, tuple(grouped[t])) for t in sorted(grouped)))


def to_notes(chart: Chart | FourKeyChart) -> tuple[Note, ...]:
    if isinstance(chart, FourKeyChart):
        return chart.notes

    starts = {}
    notes = []
    for event in chart.events:
        for action in event.actions:
            if action.kind == "hold_begin":
                starts[action.lane] = event.time
            elif action.kind == "hold_end":
                notes.append(Note(starts.pop(action.lane), action.lane, "hold", event.time))
            else:
                notes.append(Note(event.time, action.lane, action.kind))
    return tuple(sorted(notes, key=_note_order))
