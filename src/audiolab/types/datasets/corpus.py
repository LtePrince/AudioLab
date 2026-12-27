"""A corpus is an index. It owns no waveforms, parsed charts or token mappings."""

from dataclasses import dataclass, field
from pathlib import Path

SPLITS = ("train", "val", "test")
CORPUS_INDEX = "audiolab.corpus/1"


@dataclass(frozen=True, slots=True)
class Track:
    id: str
    audio: Path
    audio_hash: str
    recording: str
    split: str
    duration: float
    timestamp_count: int
    chart: Path
    chart_hash: str
    style: str
    source: str
    parent: str | None = None
    onsets: tuple[float, ...] | None = None
    level: str | None = None
    difficulty: float | None = None
    oof_source: str | None = None


@dataclass(frozen=True, slots=True)
class Corpus:
    tracks: tuple[Track, ...]
    fingerprint: str
    projection_fingerprint: str
    training_fingerprint: str
    projection: dict = field(hash=False)

    def subset(self, split: str) -> tuple[Track, ...]:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split}")
        return tuple(t for t in self.tracks if t.split == split)
