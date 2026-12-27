"""Scan one library in stable order and publish its raw index after complete validation."""

from collections.abc import Iterator
from pathlib import Path

from audiolab.utils.datasets import parse_level, read_info, write_manifest
from audiolab.utils.files import file_hash, local_file

from .validation import validate_audio, validate_chart_json


def manifest_path(root: Path, output: Path | None, *, replace: bool) -> Path:
    """Keep the manifest in the collection root without following an output symlink."""
    if not root.is_dir():
        raise NotADirectoryError(root)

    target = output or root / "manifest.json"

    if target.parent.resolve() != root or target.suffix != ".json":
        raise ValueError(f"expected a local JSON file in {root}: {target}")

    if target.is_symlink():
        raise ValueError(f"manifest must not be a symlink: {target}")

    if target.exists() and not replace:
        raise FileExistsError(f"{target} already exists, use --replace to overwrite it")

    return root / target.name


def track_folders(root: Path) -> Iterator[Path]:
    """Visit visible track directories in a stable order."""
    for folder in sorted(root.iterdir()):
        if folder.name.startswith(".") or not folder.is_dir():
            continue

        if folder.is_symlink() or (folder / "info.txt").is_symlink():
            raise ValueError(f"unexpected symlink in collection {folder}")

        yield folder


def index_collection(
    root: Path,
    output: Path | None = None,
    *,
    replace: bool = False,
) -> Path:
    """Index one collection, including an empty collection awaiting its first track."""
    root = Path(root).resolve(strict=True)
    target = manifest_path(root, output, replace=replace)
    tracks = []

    for folder in track_folders(root):
        info_path = local_file(folder, "info.txt")
        info = read_info(info_path)
        level_fields = parse_level(info.get("Level", ""))

        audio = local_file(folder, info["Song"])
        chart = local_file(folder, info["Chart"])

        picture = None
        if info.get("Picture"):
            picture = local_file(folder, info["Picture"])

        duration = validate_audio(audio)
        validate_chart_json(chart)

        audio_hash = file_hash(audio)
        chart_hash = file_hash(chart)

        track = {
            "id": folder.name,
            **level_fields,
            "origin": "info.txt",
            "audio": str(audio.relative_to(root)),
            "chart": str(chart.relative_to(root)),
            "duration": duration,
            "recording": info.get("Recording") or audio_hash,
            "audio_hash": audio_hash,
            "source_hash": chart_hash,
        }

        if picture is not None:
            track["picture"] = str(picture.relative_to(root))

        tracks.append(track)

    write_manifest(target, tracks, replace=replace)

    return target
