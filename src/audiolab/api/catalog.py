"""Read-only original song catalog. Preview never applies the training filters."""

import json
from collections import Counter, defaultdict
from collections.abc import Set
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from threading import Lock

import soundfile as sf
from PIL import Image

from audiolab.utils.charts import read_pgr
from audiolab.utils.constants import AUDIO_EXTENSIONS, nearest_lane
from audiolab.utils.datasets import parse_level, read_info, read_manifest
from audiolab.utils.files import digest, file_hash, local_file, write_json


def _tags(notes, duration, bpm):
    density = len(notes) / duration
    labels = [
        "低速" if bpm < 150 else "中速" if bpm < 190 else "高速",
        "低密度" if density < 5 else "中密度" if density < 7 else "高密度",
    ]
    if not notes:
        return labels
    grouped = defaultdict(list)
    kinds = Counter()
    for n in notes:
        grouped[n.time].append(n)
        kinds[n.kind] += 1
    if sum(len(item) > 1 for item in grouped.values()) >= len(grouped) / 4:
        labels.append("多押")
    if kinds["hold"] >= len(notes) * 0.15:
        labels.append("长条")
    if len(notes) >= 1000:
        labels.append("千物量")
    if kinds["drag"] >= len(notes) * 0.3:
        labels.append("滑键")
    taps = repeat = alt = 0
    then = -1.0
    x = 0.0
    streaks = set()
    for t, items in sorted(grouped.items()):
        if len(items) != 1 or items[0].kind != "tap":
            taps = repeat = alt = 0
            then = -1.0
            continue
        pos = items[0].hit_x
        connected = t - then <= 0.14 + 1e-12
        taps = taps + 1 if connected else 1
        repeat = repeat + 1 if connected and abs(pos - x) <= 0.06 else 1
        alt = alt + 1 if connected and (x - 0.5) * (pos - 0.5) < 0 else 1
        if taps >= 24:
            streaks.add("连打")
        if repeat >= 4:
            streaks.add("纵连")
        if alt >= 16:
            streaks.add("交互")
        then, x = t, pos
    return labels + sorted(streaks)


@dataclass(frozen=True)
class Song:
    key: str
    metadata: dict
    audio: Path
    chart: Path
    cover: Path | None

    def _raw(self):
        return read_pgr(self.chart, sf.info(self.audio).duration)

    def describe(self):
        source = self._raw()
        level = parse_level(self.metadata.get("Level", ""))
        bpm = source.main_bpm
        return dict(
            id=self.key,
            name=self.metadata.get("Name", self.key),
            composer=self.metadata.get("Composer", ""),
            charter=self.metadata.get("Charter", ""),
            level=level.get("level", ""),
            difficulty=level.get("difficulty", 0),
            has_difficulty="difficulty" in level,
            bpm=bpm,
            offset=source.offset,
            duration=source.duration,
            note_count=len(source.notes),
            audio_sha256=file_hash(self.audio),
            tags=_tags(source.notes, source.duration, bpm),
            has_cover=self.cover is not None,
        )

    def preview(self, bpm):
        source = self._raw()
        return dict(
            layout="original-4k-preview",
            bpm=bpm,
            duration=source.duration,
            notes=[
                dict(
                    time=n.time,
                    end=n.end if n.end is not None else n.time,
                    type=n.kind,
                    x=n.hit_x,
                    lane=nearest_lane(n.hit_x),
                )
                for n in sorted(source.notes, key=lambda n: n.time)
            ],
        )

    def thumbnail(self):
        if self.cover is None:
            raise LookupError("Missing illustration")
        blob = BytesIO()
        with Image.open(self.cover) as image:
            image.thumbnail((448, 336))
            image.convert("RGB").save(blob, format="JPEG", quality=85)
        return blob.getvalue()


def _media(root: Path, relative: str, suffixes: Set[str]):
    resolved = local_file(root, relative)
    if resolved.suffix.lower() not in suffixes:
        raise ValueError("Invalid song asset")
    return resolved


class Catalog:
    def __init__(self, root, home):
        self.root = Path(root).resolve()
        self.cache = home / "catalog.json"
        self.lock = Lock()

    @cached_property
    def songs(self):
        path = self.root / "manifest.json"
        rows = {}
        if not path.is_file():
            return rows
        manifest = read_manifest(self.root)
        for key, row in manifest.tracks.items():
            if "/" in key:
                raise ValueError("Invalid song identifier")
            audio = _media(self.root, row["audio"], AUDIO_EXTENSIONS)
            chart = _media(self.root, row["chart"], {".json"})
            info = chart.parent / "info.txt"
            if info.is_symlink():
                raise ValueError("Expected local song metadata")
            meta = read_info(info)
            cover = None
            if meta.get("Picture"):
                cover = _media(chart.parent, meta["Picture"], {".jpg", ".jpeg", ".png", ".webp"})
            rows[key] = Song(key, meta, audio, chart, cover)
        return rows

    def get(self, key: str):
        if key not in self.songs:
            raise LookupError("Unknown song")
        return self.songs[key]

    def _identity(self, song):
        return digest(
            [
                song.key,
                song.metadata,
                str(song.cover),
                *[
                    (str(p), p.stat().st_mtime_ns, p.stat().st_size)
                    for p in (song.audio, song.chart)
                ],
            ]
        )

    @cached_property
    def _summaries(self):
        if self.cache.is_file():
            try:
                return json.loads(self.cache.read_bytes())
            except ValueError:
                pass
        return {}

    def describe(self, key):
        song = self.get(key)
        stamp = self._identity(song)
        with self.lock:
            if "has_difficulty" not in self._summaries.get(stamp, {}):
                self._summaries[stamp] = song.describe()
            return self._summaries[stamp]

    def all(self):
        result = [self.describe(key) for key in self.songs]
        with self.lock:
            if result and not getattr(self, "_persisted", False):
                write_json(self.cache, self._summaries)
                self._persisted = True
        return result
