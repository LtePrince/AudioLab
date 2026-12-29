"""Portable Phira package. All entry names come from this writer."""

import json
import zipfile
from io import BytesIO
from pathlib import Path

import yaml
from PIL import Image

from audiolab.types.charts import Chart
from audiolab.utils.charts import decode_pgr_v3, encode_pgr_v3
from audiolab.utils.constants import AUDIO_EXTENSIONS
from audiolab.utils.files import atomic_file, encode, ensure_space


def _archive(stream, chart, audio, bpm, title, difficulty):
    suffix = audio.suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise ValueError("Unsupported Phira audio extension")
    music = "audio" + suffix
    metadata = dict(
        name=title or audio.stem,
        level="4K",
        difficulty=0.0 if difficulty is None else difficulty,
        charter="AudioLab",
        composer="Unknown",
        illustrator="AudioLab",
        chart="chart.json",
        music=music,
        illustration="illustration.png",
        format="pgr",
        offset=0.0,
    )
    with zipfile.ZipFile(stream, "w") as out:
        out.writestr("info.yml", yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False))
        out.writestr(
            "chart.json", encode(encode_pgr_v3(chart, bpm)), compress_type=zipfile.ZIP_DEFLATED
        )
        with out.open("illustration.png", "w") as fp:
            Image.new("RGB", (1280, 720), (36, 35, 54)).save(fp, format="PNG")
        out.write(audio, music)
    stream.seek(0)
    with zipfile.ZipFile(stream) as check:
        if check.testzip() is not None or yaml.safe_load(check.read("info.yml")) != metadata:
            raise ValueError("Invalid Phira package")
        result = decode_pgr_v3(json.loads(check.read("chart.json")), chart.duration)
        if len(result.events) != len(chart.events) or any(
            abs(a.time - b.time) > 1e-8 or a.actions != b.actions
            for a, b in zip(chart.events, result.events, strict=True)
        ):
            raise ValueError("PGR round trip changed the timeline or simultaneous actions")


def write_phira(
    path: Path,
    chart: Chart,
    audio: Path,
    *,
    bpm: float = 120.0,
    title: str | None = None,
    difficulty: float | None = None,
):
    ensure_space(path.parent, audio.stat().st_size)
    with atomic_file(path) as stream:
        _archive(stream, chart, audio, bpm, title, difficulty)


def pack_phira(
    chart: Chart,
    audio: Path,
    *,
    bpm: float = 120.0,
    title: str | None = None,
    difficulty: float | None = None,
) -> bytes:
    stream = BytesIO()
    _archive(stream, chart, audio, bpm, title, difficulty)
    return stream.getvalue()
