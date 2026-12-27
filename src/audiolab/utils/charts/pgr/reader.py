"""Read native PGR files and validate charts already on four static lanes."""

import json
import math
from bisect import bisect_right
from itertools import pairwise
from pathlib import Path

from audiolab.types.charts import Chart, FourKeyChart, Note, PhigrosChart, SourceNote
from audiolab.utils.constants import LANE_POSITIONS, PGR_NOTE_KINDS, TICKS_PER_BEAT, X_SCALE

from .clock import finite_number, seconds_at


class _Trajectory:
    """Piecewise linear movement in judge-line ticks. Later events win at a boundary."""

    def __init__(self, events: list, default: float, packed: bool = False):
        self.events = events
        self.starts = [e["startTime"] for e in events]
        if any(a > b for a, b in pairwise(self.starts)):
            self.events = sorted(events, key=lambda e: e["startTime"])
            self.starts.sort()
        self.default = default
        self.packed = packed

    def __call__(self, tick: float) -> float:
        if not self.events:
            return self.default
        seg = self.events[max(0, bisect_right(self.starts, tick) - 1)]
        lo, hi = finite_number(seg["startTime"]), finite_number(seg["endTime"])
        x0, x1 = finite_number(seg["start"]), finite_number(seg["end"])
        if self.packed:
            x0, x1 = math.trunc(x0 / 1000) / 880, math.trunc(x1 / 1000) / 880
        if hi <= lo:
            return x1 if tick >= hi else x0
        return x0 + (x1 - x0) * max(0.0, min(1.0, (tick - lo) / (hi - lo)))


def read_pgr(path: Path, duration: float) -> PhigrosChart:
    """Read one Phigros JSON file referenced by the collection manifest."""
    try:
        data = json.loads(path.read_bytes())
        return parse_pgr(data, duration)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def parse_pgr(data: dict, duration: float) -> PhigrosChart:
    """Resolve PGR v1/v3 note positions at contact, preserving source order."""
    try:
        version = data["formatVersion"]
        if version not in (1, 3):
            raise ValueError("only PGR 1 and 3 are supported")

        offset = finite_number(data.get("offset", 0))
        line_bpms = []
        notes = []

        for i, line in enumerate(data["judgeLineList"]):
            bpm = finite_number(line["bpm"])
            if bpm <= 0:
                raise ValueError("expected positive BPM")

            line_bpms.append(bpm)
            step = 60 / (TICKS_PER_BEAT * bpm)
            move = _Trajectory(line.get("judgeLineMoveEvents", []), 0.5, version == 1)
            rotate = _Trajectory(line.get("judgeLineRotateEvents", []), 0.0)

            for side in ("notesAbove", "notesBelow"):
                for index, raw in enumerate(line.get(side, ())):
                    tick = finite_number(raw["time"])
                    position = finite_number(raw["positionX"])
                    kind = PGR_NOTE_KINDS[raw["type"]]

                    x = move(tick) + position * X_SCALE * math.cos(math.radians(rotate(tick)))
                    start = seconds_at(tick, step, offset, duration)

                    end = None
                    if kind == "hold":
                        end_tick = tick + finite_number(raw["holdTime"])
                        end = seconds_at(end_tick, step, offset, duration)

                    notes.append(
                        SourceNote(
                            time=start,
                            kind=kind,
                            end=end,
                            hit_x=x,
                            line=i,
                            side=side,
                            index=index,
                            position=position,
                        )
                    )

        return PhigrosChart(
            duration=duration,
            notes=tuple(notes),
            format_version=version,
            offset=offset,
            line_bpms=tuple(line_bpms),
        )

    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ValueError(f"invalid PGR chart: {exc}") from exc


def parse_four_key_pgr(data: dict, duration: float) -> FourKeyChart:
    """Read a single static PGR line with four exact positions, without snapping notes."""
    if not isinstance(data, dict) or data.get("formatVersion") != 3:
        raise ValueError("expected PGR v3")

    source = parse_pgr(data, duration)

    if len(source.line_bpms) != 1:
        raise ValueError("expected exactly one judge line")

    line = data["judgeLineList"][0]

    heights = set()
    for move in line.get("judgeLineMoveEvents", []):
        if move.get("start") != 0.5 or move.get("end") != 0.5:
            raise ValueError("expected a centered judge line")
        heights.update((move.get("start2"), move.get("end2")))

    if len(heights) > 1:
        raise ValueError("expected a static judge line")

    for rotation in line.get("judgeLineRotateEvents", []):
        if rotation.get("start") != 0 or rotation.get("end") != 0:
            raise ValueError("expected a horizontal judge line")

    notes = []
    for note in source.notes:
        if note.position not in LANE_POSITIONS:
            raise ValueError(f"invalid 4K positionX: {note.position}")

        lane = LANE_POSITIONS.index(note.position)
        notes.append(Note(note.time, lane, note.kind, note.end))

    return FourKeyChart(duration, tuple(notes), bpm=source.line_bpms[0])


def decode_pgr_v3(data: dict, duration: float) -> Chart:
    """Convert a static four-lane PGR v3 chart into a synchronized event timeline."""
    return parse_four_key_pgr(data, duration).to_event_chart()
