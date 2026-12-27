"""Write static four-lane PGR v3 charts with complete hold intervals."""

from pathlib import Path

from audiolab.types.charts import Chart, FourKeyChart, to_notes
from audiolab.utils.constants import LANE_POSITIONS, PGR_TYPES, TICKS_PER_BEAT
from audiolab.utils.files import write_json

from .clock import finite_number, seconds_at


def encode_pgr_v3(chart: Chart | FourKeyChart, bpm: float | None = None) -> dict:
    """Static v3 judge line with fractional ticks. BPM controls interchange units only."""
    if bpm is None:
        bpm = chart.bpm if isinstance(chart, FourKeyChart) else 120.0

    if finite_number(bpm) <= 0:
        raise ValueError("BPM must be positive")

    rate = bpm * TICKS_PER_BEAT / 60
    step = 60 / (TICKS_PER_BEAT * bpm)
    end = max(1.0, (chart.duration + 10) * rate)

    def tick(seconds: float) -> float:
        # Recover original integer ticks only when decoding gives the identical time.
        value = seconds * rate
        integer = round(value)

        if seconds_at(integer, step, 0.0, chart.duration) == seconds:
            return integer

        return value

    def static(value):
        return dict(startTime=0.0, endTime=end, start=value, end=value)

    notes = []

    for note in to_notes(chart):
        start = tick(note.time)
        hold_time = tick(note.end) - start if note.end is not None else 0

        notes.append(
            {
                "type": PGR_TYPES[note.kind],
                "time": start,
                "positionX": LANE_POSITIONS[note.lane],
                "holdTime": hold_time,
                "speed": 1.0,
                "floorPosition": note.time,
            }
        )

    line = dict(
        bpm=bpm,
        notesAbove=notes,
        notesBelow=[],
        speedEvents=[dict(startTime=0.0, endTime=end, value=1.0, floorPosition=0.0)],
        judgeLineMoveEvents=[dict(**static(0.5), start2=0.2, end2=0.2)],
        judgeLineRotateEvents=[static(0.0)],
        judgeLineDisappearEvents=[static(1.0)],
    )
    return dict(formatVersion=3, offset=0.0, judgeLineList=[line])


def write_four_key_pgr(path: Path, chart: FourKeyChart, bpm: float | None = None) -> None:
    """Write a readable single-line PGR v3 file, leaving any existing file untouched."""
    data = encode_pgr_v3(chart, bpm)
    write_json(path, data, exclusive=True, indent=2)
