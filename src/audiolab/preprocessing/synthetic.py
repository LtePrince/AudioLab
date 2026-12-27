"""Create tiny deterministic piano, chord and silence fixtures in an independent raw library."""

from pathlib import Path

import numpy as np
import soundfile as sf

from audiolab.types.charts import FourKeyChart, Note
from audiolab.utils.charts import write_four_key_pgr
from audiolab.utils.datasets import write_manifest
from audiolab.utils.files import file_hash, publish


def _piano(notes, rate, seconds, rng):
    samples = np.zeros(round(seconds * rate))
    for note in notes:
        offset = round(note.time * rate)
        t = np.arange(len(samples) - offset) / rate
        frequency = 220 * 2 ** ((note.lane * 3 + rng.integers(0, 6)) / 12)
        decay = 0.12 if note.end is None else (note.end - note.time) * 0.8
        envelope = (1 - np.exp(-1500 * t)) * np.exp(-t / decay)
        samples[offset:] += (
            0.24 * envelope * sum(np.sin(2 * np.pi * frequency * p * t) / p for p in (1, 2, 3))
        )
    return np.clip(samples, -1, 1)


def generate_synthetic(folder: Path, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    cases = [
        ("train", "three", (Note(0.25, 0, "tap"), Note(0.7, 1, "tap"), Note(1.35, 3, "tap"))),
        ("train", "silence", ()),
        (
            "train",
            "chord",
            (
                Note(0.25, 0, "hold", 1.0),
                Note(0.25, 0, "drag"),
                Note(0.6, 1, "tap"),
                Note(0.6, 1, "tap"),
                Note(1.4, 2, "flick"),
            ),
        ),
        ("val", "spaced", (Note(0.2, 0, "tap"), Note(0.8, 1, "tap"), Note(1.5, 3, "tap"))),
        ("test", "irregular", (Note(0.4, 0, "tap"), Note(0.95, 1, "tap"), Note(1.3, 3, "tap"))),
    ]
    with publish(folder) as root:
        rows = []
        for split, key, notes in cases:
            audio = root / f"{key}.wav"
            sf.write(audio, _piano(notes, 22050, 2.0, rng), 22050)
            chart = root / f"{key}.json"
            write_four_key_pgr(chart, FourKeyChart(2.0, notes))
            rows.append(
                dict(
                    id=key,
                    split=split,
                    audio=audio.name,
                    chart=chart.name,
                    synthetic={"seed": seed, "case": key},
                    audio_hash=file_hash(audio),
                    source_hash=file_hash(chart),
                )
            )
        write_manifest(root / "manifest.json", rows, source="synthetic")
    return Path(folder) / "manifest.json"
