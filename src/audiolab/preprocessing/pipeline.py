"""Map a stream of checked raw charts and commit one complete projection."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from audiolab.types.charts import FourKeyChart, PhigrosChart
from audiolab.utils.charts import read_pgr, write_four_key_pgr
from audiolab.utils.datasets import read_manifest
from audiolab.utils.files import publication_target, publish

from .config import ProjectionSettings
from .indexing import iter_sources, validate_files
from .projection import FourKeyProjector, FreeXProjector
from .writers import FourKeyWriter, FreeXWriter


class Projector[T](Protocol):
    def project(self, source: PhigrosChart) -> T: ...


class ProjectionWriter[T](Protocol):
    def write(self, root: Path, records: Iterable[tuple[dict, T]]) -> dict: ...


@dataclass(frozen=True, slots=True)
class ProjectionPipeline[T]:
    projector: Projector[T]
    writer: ProjectionWriter[T]

    def _records(self, sources: list[Path], root: Path) -> Iterator[tuple[dict, T]]:
        for row, path in iter_sources(sources, root):
            source = read_pgr(path, row["duration"])
            yield row, self.projector.project(source)

    def run(
        self,
        sources: list[Path],
        output: Path,
        *,
        replacement_check: Callable[[Path], None] | None = None,
    ) -> dict:
        output = Path(output)
        with publish(output, sources=sources, replace=replacement_check is not None) as root:
            summary = self.writer.write(root, self._records(sources, root))
            if replacement_check is not None and output.exists():
                replacement_check(output)
            return summary


def project_one(
    manifest: Path,
    track_id: str,
    settings: ProjectionSettings | None = None,
) -> FourKeyChart:
    """Validate only the requested recording and apply the batch mapping policy."""
    collection = read_manifest(manifest)
    files = validate_files(collection.root, collection.select(track_id))
    source = read_pgr(files.chart, files.duration)
    return FourKeyProjector(settings or ProjectionSettings()).project(source).chart


def export_one(
    manifest: Path,
    track_id: str,
    output: Path,
    settings: ProjectionSettings | None = None,
    *,
    bpm: float | None = None,
) -> None:
    """Keep generated files out of the original collection, including linked directories."""
    target = publication_target(output, [manifest])
    write_four_key_pgr(target, project_one(manifest, track_id, settings), bpm)


def project_4k(
    sources: list[Path],
    output: Path,
    settings: ProjectionSettings | None = None,
    *,
    bpm: float | None = None,
    replace: bool = False,
) -> dict:
    rules = settings or ProjectionSettings()
    writer = FourKeyWriter(rules, bpm)
    pipeline = ProjectionPipeline(FourKeyProjector(rules), writer)
    return pipeline.run(
        sources, output, replacement_check=writer.validate_replacement if replace else None
    )


def project_freex(sources: list[Path], output: Path) -> dict:
    return ProjectionPipeline(FreeXProjector(), FreeXWriter()).run(sources, output)
