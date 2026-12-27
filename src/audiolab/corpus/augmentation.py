"""Materialize paired speed variants of a frozen training split."""

import math
from pathlib import Path

from audiolab.types.charts import FourKeyChart, scale_chart, to_notes
from audiolab.types.datasets import Track
from audiolab.utils.charts import write_four_key_pgr
from audiolab.utils.datasets import open_index, read_chart, verify_audio, write_projected
from audiolab.utils.files import ensure_space, file_hash, publish


def _variant(
    track: Track,
    root: Path,
    name: str,
    source: str,
    speed: float,
    fingerprint: str,
) -> dict:
    import soundfile as sf
    from scipy.signal import resample

    verify_audio(track)
    original = read_chart(track)
    wave, rate = sf.read(track.audio, dtype="float32", always_2d=True)
    if abs(len(wave) / rate - original.duration) > 1e-6:
        raise ValueError(f"wrong recording duration: {track.id}")
    n = max(1, round(len(wave) / speed))
    ensure_space(root, n * 4 * wave.shape[1])
    duration = n / rate
    ratio = duration / original.duration
    transformed = scale_chart(original, duration)
    notes = FourKeyChart(duration, to_notes(transformed))
    audio = root / "audio" / f"{name}.wav"
    sf.write(audio, resample(wave, n, axis=0), rate, subtype="FLOAT")
    chart = root / "charts" / f"{name}.json"
    write_four_key_pgr(chart, notes)
    key = f"{track.id}@{speed}x"
    row = {
        "id": key,
        "source": source,
        "source_id": key,
        "source_hash": track.chart_hash,
        "audio": audio.relative_to(root).as_posix(),
        "audio_hash": file_hash(audio),
        "chart": chart.relative_to(root).as_posix(),
        "chart_hash": file_hash(chart),
        "duration": duration,
        "recording": track.recording,
        "split": "train",
        "style": track.style,
        "parent": track.id,
        "augmentation": {"speed": speed, "ratio": ratio, "dataset": fingerprint},
        "note_count": len(notes.notes),
        "timestamp_count": len(transformed.events),
        "bpm": notes.bpm,
    }
    if track.level is not None:
        row["level"] = track.level
    if track.difficulty is not None:
        row["difficulty"] = track.difficulty
    if track.onsets is not None:
        row["onsets"] = [min(time * ratio, duration) for time in track.onsets]
        row["oof_source"] = track.oof_source
    return row


def augment(dataset: Path, output: Path, speed: float) -> Path:
    """Return a new projected manifest that can be combined with the parent projections."""
    if not math.isfinite(speed) or not 0.5 <= speed <= 2.0 or speed == 1.0:
        raise ValueError("choose a speed in [0.5,2] different from 1")
    corpus = open_index(dataset)
    training = corpus.subset("train")
    if not training:
        raise ValueError("no training data")
    output = Path(output)
    with publish(output, sources=[dataset]) as root:
        (root / "audio").mkdir()
        records = [
            _variant(track, root, f"{i:06}", output.name, speed, corpus.fingerprint)
            for i, track in enumerate(training)
        ]
        write_projected(root, records, corpus.projection)
    return output / "manifest.json"
