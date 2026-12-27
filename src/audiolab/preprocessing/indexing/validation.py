"""Verify media on initial scans and verify referenced files before projection."""

import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from audiolab.types.datasets import TrackFiles
from audiolab.utils.files import file_hash, local_file


def validate_audio(path: Path) -> float:
    """Decode the waveform in blocks and return its duration in seconds."""
    try:
        with sf.SoundFile(path) as audio:
            if audio.frames <= 0 or audio.samplerate <= 0 or audio.channels <= 0:
                raise ValueError(f"invalid audio dimensions: {path}")

            decoded_frames = 0

            for block in audio.blocks(blocksize=65_536, dtype="float32"):
                if not np.isfinite(block).all():
                    raise ValueError(f"non-finite audio samples: {path}")

                decoded_frames += len(block)

            if decoded_frames != audio.frames:
                raise ValueError(
                    f"incomplete audio: {path} ({decoded_frames}/{audio.frames} frames)"
                )

            return decoded_frames / audio.samplerate

    except sf.SoundFileError as exc:
        raise ValueError(f"cannot decode audio {path}: {exc}") from exc


def validate_chart_json(path: Path) -> None:
    """Check the chart JSON. Projection handles PGR note and timing rules."""

    def reject_constant(value: str) -> None:
        raise ValueError(f"invalid JSON number {value}")

    try:
        chart = json.loads(path.read_bytes(), parse_constant=reject_constant)
    except ValueError as exc:
        raise ValueError(f"invalid chart JSON in {path}: {exc}") from exc

    if not isinstance(chart, dict):
        raise ValueError(f"expected a JSON object in {path}")


def _asset(root: Path, row: dict, field: str) -> Path:
    name = row.get(field)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"invalid {field} path for {row['id']}")

    return local_file(root, name)


def _audio_duration(path: Path) -> float:
    try:
        info = sf.info(path)
    except sf.SoundFileError as exc:
        raise ValueError(f"cannot read audio {path}: {exc}") from exc

    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(f"invalid audio duration: {path}")

    return info.frames / info.samplerate


def validate_files(root: Path, row: dict, *, require_audio: bool = False) -> TrackFiles:
    """Check referenced files and the recording clock before decoding the PGR."""
    key = row["id"]
    chart = _asset(root, row, "chart")
    source_hash = file_hash(chart)
    if "source_hash" in row and row["source_hash"] != source_hash:
        raise ValueError(f"changed chart for {key}: {chart}")

    duration = row.get("duration")
    if "duration" in row and (
        type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
    ):
        raise ValueError(f"invalid duration for {key}")

    picture = _asset(root, row, "picture") if "picture" in row else None
    if not require_audio and "audio" not in row and "audio_hash" not in row:
        if duration is None:
            raise ValueError(f"missing recording duration for {key}")

        return TrackFiles(chart, source_hash, duration, picture=picture)

    audio = _asset(root, row, "audio")
    audio_hash = file_hash(audio)
    if "audio_hash" in row and row["audio_hash"] != audio_hash:
        raise ValueError(f"changed audio for {key}: {audio}")

    measured = _audio_duration(audio)
    if duration is not None and not math.isclose(duration, measured, abs_tol=1e-6):
        raise ValueError(f"recording duration mismatch for {key}: {audio}")

    return TrackFiles(chart, source_hash, measured, audio, audio_hash, picture)
