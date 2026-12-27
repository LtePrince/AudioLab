"""Load a corpus and its partition, decoding referenced four-lane PGR charts on demand."""

import json
from hashlib import sha256
from itertools import pairwise
from math import isfinite
from pathlib import Path

from audiolab.types.charts import Chart
from audiolab.types.datasets import CORPUS_INDEX, SPLITS, Corpus, Track
from audiolab.utils.charts import decode_pgr_v3
from audiolab.utils.files import artifact_path, digest, file_hash, read_object, write_json


def _membership(splits: dict) -> dict[str, str]:
    if set(splits) != set(SPLITS) or not all(isinstance(v, list) for v in splits.values()):
        raise ValueError("invalid split names")
    partition = {}
    for name, ids in splits.items():
        for key in ids:
            if not isinstance(key, str) or not key or key in partition:
                raise ValueError(f"invalid or duplicate split assignment for {key!r}")
            partition[key] = name
    return partition


def _chart_directories(base: Path, index: dict) -> set[Path]:
    # Resolve source directories once. Reading one corpus must not require loading
    # upstream manifests or deriving the partition again.
    source = index.get("split_source")
    sources = source.get("sources") if isinstance(source, dict) else None
    if not isinstance(sources, list) or not sources:
        raise ValueError("missing projection sources")
    directories = set()
    for item in sources:
        if not isinstance(item, dict) or not item.get("fingerprint"):
            raise ValueError("missing projection fingerprint")
        root = item.get("root")
        if not isinstance(root, str) or not root or Path(root).is_absolute():
            raise ValueError("expected a relative projection path")
        directories.add((base / root).resolve() / "charts")
    return directories


def _track(row: dict, split: str, base: Path, directories: set[Path]) -> Track:
    for field in ("recording", "audio_hash", "chart_hash", "style", "source", "chart", "audio"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"invalid {field} for track {row['id']}")
    chart = (base / row["chart"]).resolve()
    if (
        chart.parent not in directories
        or Path(row["chart"]).is_absolute()
        or Path(row["audio"]).is_absolute()
    ):
        raise ValueError(
            f"invalid asset path or chart outside the charts directory for {row['id']}"
        )
    duration = row.get("duration")
    count = row.get("timestamp_count")
    if (
        type(duration) not in (int, float)
        or not isfinite(duration)
        or duration <= 0
        or type(count) is not int
        or count < 0
    ):
        raise ValueError("invalid track dimensions")
    if (row.get("parent") or "onsets" in row) and split != "train":
        raise ValueError("derived samples and out-of-fold conditions belong to training only")
    if "onsets" in row:
        times = row["onsets"]
        if (
            not row.get("oof_source")
            or not isinstance(times, list)
            or any(type(t) not in (int, float) or not 0 <= t <= duration for t in times)
            or any(a >= b for a, b in pairwise(times))
        ):
            raise ValueError(f"invalid out-of-fold cues for {row['id']}")
    return Track(
        id=row["id"],
        audio=(base / row["audio"]).resolve(),
        audio_hash=row["audio_hash"],
        recording=row["recording"],
        split=split,
        duration=duration,
        timestamp_count=count,
        chart=chart,
        chart_hash=row["chart_hash"],
        style=row["style"],
        source=row["source"],
        parent=row.get("parent"),
        onsets=tuple(row["onsets"]) if "onsets" in row else None,
        level=row.get("level"),
        difficulty=row.get("difficulty"),
        oof_source=row.get("oof_source"),
    )


def open_index(path: Path) -> Corpus:
    file = artifact_path(path)
    index = read_object(file)
    if index.get("format") != CORPUS_INDEX:
        raise ValueError(f"expected a {CORPUS_INDEX} manifest: {file}. Run build_corpus first")
    base = file.parent
    splits = read_object(base / "splits.json")
    fingerprint = index.pop("fingerprint", None)
    if digest({"index": index, "splits": splits}) != fingerprint:
        raise ValueError("manifest or splits changed")
    if not isinstance(index.get("projection"), dict) or not isinstance(index.get("tracks"), list):
        raise ValueError("invalid corpus manifest")
    directories = _chart_directories(base, index)
    partition = _membership(splits)
    tracks = []
    train = []
    groups = {}
    for row in index["tracks"]:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or key not in partition:
            raise ValueError(f"missing or duplicate chart ID {key!r}")
        split = partition.pop(key)
        track = _track(row, split, base, directories)
        for field in ("audio_hash", "recording"):
            if groups.setdefault((field, row[field]), split) != split:
                raise ValueError(f"leaking recording group {key}")
        tracks.append(track)
        if split == "train":
            train.append((key, track.recording, track.audio_hash, track.chart_hash, track.style))
    if partition or not tracks:
        raise ValueError("incomplete corpus index")
    return Corpus(
        tracks=tuple(tracks),
        fingerprint=fingerprint,
        projection_fingerprint=digest(index["projection"]),
        training_fingerprint=digest(sorted(train)),
        projection=index["projection"],
    )


def write_corpus(
    root: Path, tracks: list[dict], splits: dict, projection: dict, split_source: dict
) -> Corpus:
    """Write into a staging directory. Validate the same contract training will read."""
    index = dict(
        format=CORPUS_INDEX, projection=projection, split_source=split_source, tracks=tracks
    )
    index["fingerprint"] = digest({"index": index, "splits": splits})
    write_json(root / "manifest.json", index, indent=2, exclusive=True)
    write_json(root / "splits.json", splits, indent=2, exclusive=True)
    return open_index(root)


def read_chart(track: Track) -> Chart:
    raw = track.chart.read_bytes()
    if sha256(raw).hexdigest() != track.chart_hash:
        raise ValueError(f"chart checksum changed for {track.id}")
    chart = decode_pgr_v3(json.loads(raw), track.duration)
    if len(chart.events) != track.timestamp_count:
        raise ValueError(f"chart dimensions changed for {track.id}")
    return chart


def verify_audio(track: Track) -> None:
    if file_hash(track.audio) != track.audio_hash:
        raise ValueError(f"recording changed for {track.id}")
