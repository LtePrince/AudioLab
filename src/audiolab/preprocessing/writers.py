"""Publish chart files and their provenance using the selected output format."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from audiolab.types.charts import FreeXChart, ProjectionResult
from audiolab.utils.charts import write_four_key_pgr, write_freex
from audiolab.utils.constants import LANE_CENTERS
from audiolab.utils.datasets import read_projected, write_freex_index, write_projected
from audiolab.utils.files import file_hash

from .audit import write_audit, write_decisions
from .config import ProjectionSettings


@dataclass(frozen=True, slots=True)
class FourKeyWriter:
    settings: ProjectionSettings
    bpm: float | None = None

    def write(self, root: Path, records: Iterable[tuple[dict, ProjectionResult]]) -> dict:
        tracks = []
        reports = []
        log_path = root / "projection/conflicts.jsonl"
        log_path.parent.mkdir()
        with log_path.open("x", encoding="utf-8") as log:
            for index, (row, result) in enumerate(records):
                name = f"{index:06}.json"
                path = root / "charts" / name
                chart = result.chart
                write_four_key_pgr(path, chart, self.bpm)

                # Count distinct contacts without turning physical notes into events.
                timestamps = {note.time for note in chart.notes}
                timestamps.update(note.end for note in chart.notes if note.end is not None)
                tracks.append(
                    {
                        **row,
                        "chart": path.relative_to(root).as_posix(),
                        "chart_hash": file_hash(path),
                        "bpm": chart.bpm if self.bpm is None else self.bpm,
                        "note_count": len(chart.notes),
                        "timestamp_count": len(timestamps),
                    }
                )
                reports.append(write_decisions(root, name, row, result, log))

        if not tracks:
            raise ValueError("no tracks in the selected collections")
        policy = {"version": "static-4k/1", "centers": LANE_CENTERS, **asdict(self.settings)}
        fingerprint = write_projected(root, tracks, policy)
        return write_audit(root, {"tracks": len(tracks), "fingerprint": fingerprint}, reports)

    @staticmethod
    def validate_replacement(root: Path) -> None:
        """Refuse to remove a corpus, an unrelated directory, or extra user files."""
        root = root.resolve()
        manifest = read_projected(root)
        generated = {
            root / "manifest.json",
            root / "audit.json",
            root / "charts",
            root / "projection",
            root / "projection/conflicts.jsonl",
        }
        for row in manifest.tracks:
            name = Path(row["chart"]).name
            generated.add(root / "charts" / name)
            generated.add(root / "projection" / name)

        for path in root.rglob("*"):
            if path.is_symlink() or path not in generated:
                raise ValueError(f"unexpected file in 4K projection: {path}")


class FreeXWriter:
    def write(self, root: Path, records: Iterable[tuple[dict, FreeXChart]]) -> dict:
        tracks = []
        for index, (row, chart) in enumerate(records):
            relative = f"charts/{index:06}.json"
            write_freex(root / relative, chart)
            tracks.append(
                {
                    **row,
                    "chart": relative,
                    "chart_hash": file_hash(root / relative),
                    "note_count": len(chart.notes),
                }
            )
        fingerprint = write_freex_index(root, tracks)
        return {
            "tracks": len(tracks),
            "notes": sum(t["note_count"] for t in tracks),
            "fingerprint": fingerprint,
        }
