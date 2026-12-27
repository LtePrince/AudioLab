"""Time, lane and note constraints shared by source and projected charts."""

from math import isfinite

from audiolab.utils.constants import NOTE_KINDS


def _positive_time(value: float, *, zero: bool = True) -> None:
    if (
        type(value) not in (int, float)
        or not isfinite(value)
        or value < 0
        or (not zero and value == 0)
    ):
        raise ValueError(f"invalid time {value!r}")


def _check_lane(lane: int) -> None:
    if type(lane) is not int or lane not in range(4):
        raise ValueError(f"expected a lane in [0, 3], got {lane!r}")


def _check_note(kind: str, time: float, end: float | None) -> None:
    if kind not in NOTE_KINDS or (kind == "hold") != (end is not None):
        raise ValueError("each hold needs exactly one end and other keys have none")
    _positive_time(time)
    if end is not None:
        _positive_time(end)
        if end <= time:
            raise ValueError("hold end must be after its start")
