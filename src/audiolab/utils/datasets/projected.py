"""Manifests for four-lane and continuous-coordinate chart projections."""

from math import isfinite
from pathlib import Path

from audiolab.types.datasets import PROJECTED_INDEX, ProjectedManifest
from audiolab.utils.files import artifact_path, digest, read_object, write_json


def _validate(root: Path, records: list[dict], projection: dict) -> None:
    if not isinstance(projection, dict) or not projection:
        raise ValueError("missing projection settings")
    if not isinstance(records, list) or not records:
        raise ValueError("no tracks in projection")
    ids = set()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("invalid projected track")
        for name in (
            "id",
            "source",
            "source_id",
            "recording",
            "style",
            "audio",
            "audio_hash",
            "chart",
            "chart_hash",
        ):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise ValueError(f"missing {name} in projected track {row.get('id')!r}")
        key = row["id"]
        if key in ids:
            raise ValueError(f"duplicate projected track ID {key!r}")
        ids.add(key)
        duration = row.get("duration")
        if type(duration) not in (int, float) or not isfinite(duration) or duration <= 0:
            raise ValueError(f"invalid projected track duration for {key}")
        for count in ("timestamp_count", "note_count"):
            if type(row.get(count)) is not int or row[count] < 0:
                raise ValueError(f"invalid {count} for {key}")
        chart = Path(row["chart"])
        if (
            chart.parent != Path("charts")
            or chart.suffix != ".json"
            or (root / chart).resolve().parent != root / "charts"
        ):
            raise ValueError(f"chart must be inside the projection's charts directory for {key}")
        if Path(row["audio"]).is_absolute():
            raise ValueError(f"expected a relative audio reference for {key}")


def read_projected(path: Path) -> ProjectedManifest:
    file = artifact_path(path)
    data = read_object(file)
    if data.get("format") != PROJECTED_INDEX:
        raise ValueError(f"expected a projected 4K manifest in {file}")
    fingerprint = data.pop("fingerprint", None)
    if fingerprint != digest(data):
        raise ValueError(f"projection manifest changed: {file}")
    _validate(file.parent, data.get("tracks"), data.get("projection"))
    return ProjectedManifest(file.parent, tuple(data["tracks"]), data["projection"], fingerprint)


def write_projected(root: Path, tracks: list[dict], projection: dict) -> str:
    _validate(root.resolve(), tracks, projection)
    manifest = dict(format=PROJECTED_INDEX, projection=projection, tracks=tracks)
    manifest["fingerprint"] = digest(manifest)
    write_json(root / "manifest.json", manifest, indent=2, exclusive=True)
    return manifest["fingerprint"]


def write_freex_index(root: Path, tracks: list[dict]) -> str:
    index = {
        "format": "audiolab.freex-index/1",
        "tracks": tracks,
        "coordinate": "screen-width-at-contact",
        "time_unit": "second",
    }
    index["fingerprint"] = digest(index)
    write_json(root / "manifest.json", index, exclusive=True)
    return index["fingerprint"]
