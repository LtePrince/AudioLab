"""The four-lane projection policy is independent of training settings."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ProjectionSettings:
    max_actions_per_lane: int = 2
    count_releases: bool = True
    hold_priority: str = "earliest"
    tie_break: str = "source_order"

    def __post_init__(self):
        if (
            type(self.max_actions_per_lane) is not int
            or self.max_actions_per_lane != 2
            or type(self.count_releases) is not bool
        ):
            raise ValueError("4K uses a two-action limit, count_releases must be boolean")
        if self.hold_priority != "earliest" or self.tie_break != "source_order":
            raise ValueError("unknown conflict policy")

    @classmethod
    def load(cls, path: Path) -> "ProjectionSettings":
        with Path(path).open("rb") as stream:
            config = tomllib.load(stream)
        extra = config.keys() - {"projection"}
        if extra:
            raise ValueError(f"unexpected configuration sections in {path}: {sorted(extra)}")
        try:
            return cls(**config.get("projection", {}))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid projection configuration in {path}: {exc}") from exc
