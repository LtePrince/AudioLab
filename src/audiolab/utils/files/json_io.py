"""Stable JSON fingerprints and optional human-readable files."""

import hashlib
import json
from pathlib import Path

from .storage import atomic_file


def encode(obj) -> bytes:
    """Canonical bytes for fingerprints and machine-readable artifacts."""
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def digest(obj) -> str:
    return hashlib.sha256(encode(obj)).hexdigest()


def write_json(
    path: Path,
    obj,
    *,
    exclusive: bool = False,
    indent: int | None = None,
) -> None:
    """Keep insertion order and a final newline when indentation is requested."""
    if indent is None:
        data = encode(obj)
    else:
        text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=indent)
        data = (text + "\n").encode("utf-8")

    with atomic_file(path, exclusive=exclusive) as stream:
        stream.write(data)


def read_object(path: Path) -> dict:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def artifact_path(path: Path, name: str = "manifest.json") -> Path:
    """Accept the artifact directory or the file itself."""
    path = Path(path).resolve(strict=True)
    return path / name if path.is_dir() else path
