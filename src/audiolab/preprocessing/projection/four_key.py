"""Pure physical mapping, preserving every accepted hold as a single interval."""

from dataclasses import dataclass

from audiolab.types.charts import FourKeyChart, Note, PhigrosChart, ProjectionResult, SourceChart
from audiolab.utils.constants import LANE_CENTERS, nearest_lane

from ..config import ProjectionSettings
from .conflicts import MappedNote, resolve_conflicts


def assign_lanes(source: SourceChart) -> list[MappedNote]:
    """Choose the closest center, recording near ties for review."""
    mapped = []
    for index, note in enumerate(source.notes):
        lane = nearest_lane(note.hit_x)
        nearest = abs(note.hit_x - LANE_CENTERS[lane])
        tie = any(
            other != lane and abs(abs(note.hit_x - x) - nearest) < 1e-12
            for other, x in enumerate(LANE_CENTERS)
        )
        mapped.append(MappedNote(index, note, lane, tie))
    return mapped


@dataclass(frozen=True, slots=True)
class FourKeyProjector:
    settings: ProjectionSettings = ProjectionSettings()

    def project(self, source: SourceChart) -> ProjectionResult:
        mapped = assign_lanes(source)
        conflicts = resolve_conflicts(mapped, self.settings)

        notes = tuple(
            Note(item.source.time, item.lane, item.source.kind, item.source.end)
            for item in mapped
            if item.keep
        )
        bpm = source.main_bpm if isinstance(source, PhigrosChart) else 120.0
        chart = FourKeyChart(source.duration, notes, bpm)
        decisions = [item.decision() for item in mapped]

        return ProjectionResult(chart, decisions, conflicts)
