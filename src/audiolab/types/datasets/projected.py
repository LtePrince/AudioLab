"""Index of physical four-lane chart files produced before corpus selection."""

from dataclasses import dataclass
from pathlib import Path

PROJECTED_INDEX = "audiolab.projected-4k/1"


@dataclass(frozen=True, slots=True)
class ProjectedManifest:
    root: Path
    tracks: tuple[dict, ...]
    projection: dict
    fingerprint: str
