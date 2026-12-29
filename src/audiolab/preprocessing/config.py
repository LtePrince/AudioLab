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
        if type(self.max_actions_per_lane) is not int or self.max_actions_per_lane not in (1, 2):
            raise ValueError("max_actions_per_lane must be 1 or 2")
        if self.count_releases is not True:
            raise ValueError("count_releases must be true for 4K projection")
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
