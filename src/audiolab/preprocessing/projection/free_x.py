"""Retain every physical note at its horizontal coordinate at contact."""

from audiolab.types.charts import FreeXChart, FreeXNote, SourceChart


class FreeXProjector:
    def project(self, source: SourceChart) -> FreeXChart:
        notes = tuple(
            FreeXNote(n.time, n.hit_x, n.kind, n.end, n.line, n.side, n.index)
            for n in sorted(source.notes, key=lambda note: note.time)
        )
        return FreeXChart(source.duration, notes)
