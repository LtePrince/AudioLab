"""Synchronized actions and their timeline in seconds."""

from collections.abc import Iterable
from dataclasses import dataclass

from audiolab.utils.constants import ACTION_KINDS

from ._validation import _check_lane, _positive_time


@dataclass(frozen=True, slots=True)
class Action:
    lane: int
    kind: str

    def __post_init__(self):
        _check_lane(self.lane)
        if self.kind not in ACTION_KINDS:
            raise ValueError(f"unsupported action {self.kind!r}")


type Word = tuple[Action, ...]


def canonical_actions(actions: Iterable[Action]) -> Word:
    """Canonical simultaneous multiset. A release precedes a new hold."""
    packed = tuple(actions)
    if not packed or not all(isinstance(a, Action) for a in packed):
        raise ValueError("expected one or more actions")
    return tuple(
        sorted(packed, key=lambda a: (a.lane, a.kind != "hold_end", ACTION_KINDS.index(a.kind)))
    )


def advance_holds(held: frozenset[int], actions: Word) -> frozenset[int]:
    active = set(held)
    for kind in ("hold_end", "hold_begin"):
        for action in actions:
            if action.kind != kind:
                continue
            if kind == "hold_end":
                if action.lane not in active:
                    raise ValueError("hold release without start")
                active.remove(action.lane)
            else:
                if action.lane in active:
                    raise ValueError("overlapping holds on one lane")
                active.add(action.lane)
    return frozenset(active)


@dataclass(frozen=True, slots=True)
class Event:
    time: float
    actions: Word

    def __post_init__(self):
        _positive_time(self.time)
        object.__setattr__(self, "actions", canonical_actions(self.actions))

    @property
    def has_attack(self) -> bool:
        return any(a.kind != "hold_end" for a in self.actions)


@dataclass(frozen=True, slots=True)
class Chart:
    """A timeline of simultaneous actions, before any vocabulary lookup."""

    duration: float
    events: tuple[Event, ...]

    def __post_init__(self):
        _positive_time(self.duration, zero=False)
        object.__setattr__(self, "events", tuple(self.events))
        held = frozenset()
        previous = -1.0
        for event in self.events:
            if not isinstance(event, Event) or not previous < event.time <= self.duration:
                raise ValueError("event times must increase within recording duration")
            held = advance_holds(held, event.actions)
            previous = event.time
        if held:
            raise ValueError("unterminated holds")


def onset_times(chart: Chart) -> tuple[float, ...]:
    return tuple(event.time for event in chart.events if event.has_attack)


def scale_chart(chart: Chart, duration: float) -> Chart:
    """Align all events to the sample-rounded audio duration after a speed change."""
    if duration == chart.duration:
        return chart
    ratio = duration / chart.duration
    return Chart(
        duration, tuple(Event(min(duration, e.time * ratio), e.actions) for e in chart.events)
    )
