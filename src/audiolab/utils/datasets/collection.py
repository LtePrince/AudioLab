"""The info.txt metadata and versioned raw library manifest shared by preview and indexing."""

import json
import re
from pathlib import Path

from audiolab.types.datasets import RawManifest
from audiolab.utils.files import local_file, write_json

RAW_FORMAT = "audiolab.raw/1"
INFO_FIELDS = {"Song", "Chart", "Level", "Picture", "Recording", "Name", "Composer", "Charter"}


def read_info(path: Path) -> dict[str, str]:
    """Read file references, the original level label and the recording group."""
    fields = {}
    lines = path.read_text(encoding="utf-8-sig").splitlines()

    for line in lines:
        key, separator, value = line.partition(":")
        key = key.strip()

        if not separator or key not in INFO_FIELDS:
            continue

        if key in fields:
            raise ValueError(f"duplicate {key} in {path}")

        fields[key] = value.strip()

    for key in ("Song", "Chart"):
        if not fields.get(key):
            raise ValueError(f"missing {key} in {path}")

    return fields


def parse_level(value: str) -> dict[str, str | float]:
    """Split 'IN Lv.14.7' into a level label and a numeric chart difficulty."""
    if not value:
        return {}

    match = re.fullmatch(r"(.+?)\s+Lv\.\s*(\d+(?:\.\d+)?)", value, re.IGNORECASE)

    if match is None:
        return {"level": value}

    label, difficulty = match.groups()

    return {
        "level": label,
        "difficulty": float(difficulty),
    }


def read_manifest(path: Path) -> RawManifest:
    """Accept a collection directory or its manifest, preserving track order."""
    path = Path(path).resolve(strict=True)
    if path.is_dir():
        path = local_file(path, "manifest.json")

    try:
        data = json.loads(path.read_bytes())
    except ValueError as exc:
        raise ValueError(f"invalid manifest {path}: {exc}") from exc

    if not isinstance(data, dict) or data.get("format") != RAW_FORMAT:
        raise ValueError(f"expected a {RAW_FORMAT} collection manifest: {path}")

    source = data.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"invalid source in {path}")

    rows = data.get("tracks")
    if not isinstance(rows, list):
        raise ValueError(f"expected a tracks array in {path}")

    tracks = {}
    for index, row in enumerate(rows):
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"invalid ID at tracks[{index}] in {path}")
        if key in tracks:
            raise ValueError(f"duplicate track ID {key!r} in {path}")

        tracks[key] = row

    return RawManifest(path.parent, source, tracks)


def write_manifest(
    target: Path, tracks: list[dict], *, replace: bool = False, source: str | None = None
) -> None:
    """Write the complete manifest atomically, keeping Unicode names readable."""
    manifest = {
        "format": RAW_FORMAT,
        "source": source or target.parent.name,
        "tracks": tracks,
    }

    write_json(target, manifest, exclusive=not replace, indent=2)
