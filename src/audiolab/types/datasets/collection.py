"""Physical assets and named chart collections before projection."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RawManifest:
    root: Path
    source: str
    tracks: dict[str, dict]

    def select(self, track_id: str) -> dict:
        if track_id not in self.tracks:
            raise ValueError(f"unknown track {track_id!r} in {self.root}")

        return self.tracks[track_id]


@dataclass(frozen=True, slots=True)
class TrackFiles:
    chart: Path
    source_hash: str
    duration: float
    audio: Path | None = None
    audio_hash: str | None = None
    picture: Path | None = None
