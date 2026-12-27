"""Stream checked source references, qualified across multiple libraries."""

import os
from collections.abc import Iterator
from pathlib import Path

from audiolab.utils.datasets import read_manifest

from .validation import validate_files


def iter_sources(sources: list[Path], output: Path) -> Iterator[tuple[dict, Path]]:
    """Keep source references relative to the new dataset, without copying audio."""
    seen = set()

    for path in sources:
        manifest = read_manifest(path)

        for source_id, row in manifest.tracks.items():
            key = source_id if len(sources) == 1 else f"{manifest.source}:{source_id}"
            if key in seen:
                raise ValueError(f"duplicate chart ID {key!r} across sources")
            seen.add(key)

            files = validate_files(manifest.root, row, require_audio=True)
            record = {
                "id": key,
                "source": manifest.source,
                "source_id": source_id,
                "source_hash": files.source_hash,
                "audio": os.path.relpath(files.audio, output),
                "audio_hash": files.audio_hash,
                "duration": files.duration,
                "recording": row.get("recording", files.audio_hash),
                "style": row.get("style", "default"),
            }

            for field in (
                "level",
                "difficulty",
                "origin",
                "split",
                "parent",
                "augmentation",
                "synthetic",
                "onsets",
                "oof_source",
            ):
                if field in row:
                    record[field] = row[field]

            if files.picture is not None:
                record["picture"] = os.path.relpath(files.picture, output)

            yield record, files.chart
