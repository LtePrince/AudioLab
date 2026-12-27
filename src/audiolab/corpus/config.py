"""Independent settings for building a corpus and fitting a vocabulary."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


def _read(path: Path, sections: set[str]) -> dict:
    with Path(path).open("rb") as stream:
        tables = tomllib.load(stream)
    extra = tables.keys() - sections
    if extra or not all(isinstance(v, dict) for v in tables.values()):
        raise ValueError(f"expected only {sorted(sections)} tables in {path}")
    return tables


@dataclass(frozen=True, slots=True)
class SplitSettings:
    val_percent: int = 10
    test_percent: int = 5
    seed: int = 42

    def __post_init__(self):
        if not all(
            type(x) is int and x >= 0 for x in (self.val_percent, self.test_percent, self.seed)
        ):
            raise ValueError("expected non-negative integer split parameters")
        if self.val_percent + self.test_percent >= 100:
            raise ValueError("no training recordings left")


@dataclass(frozen=True, slots=True)
class FilterSettings:
    levels: tuple[str, ...] = ()
    styles: tuple[str, ...] = ()

    def __post_init__(self):
        for field in ("levels", "styles"):
            values = getattr(self, field)
            if not isinstance(values, (list, tuple)) or not all(
                isinstance(v, str) and v.strip() for v in values
            ):
                raise ValueError(f"expected an array of non-empty names for {field}")
            object.__setattr__(self, field, tuple(values))


@dataclass(frozen=True, slots=True)
class CorpusConfig:
    split: SplitSettings = SplitSettings()
    filter: FilterSettings = FilterSettings()

    @classmethod
    def load(cls, path: Path) -> "CorpusConfig":
        tables = _read(path, {"split", "filter"})
        try:
            return cls(
                SplitSettings(**tables.get("split", {})),
                FilterSettings(**tables.get("filter", {})),
            )
        except TypeError as exc:
            raise ValueError(f"invalid corpus configuration: {exc}") from exc


@dataclass(frozen=True, slots=True)
class VocabularySettings:
    min_count: int = 1
    min_songs: int = 1
    max_size: int | None = None
    style: str | None = None

    def __post_init__(self):
        for value in (
            self.min_count,
            self.min_songs,
            self.max_size if self.max_size is not None else 1,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError("vocabulary thresholds must be positive integers")
        if self.style is not None and (not isinstance(self.style, str) or not self.style.strip()):
            raise ValueError("style must be a non-empty name")

    @classmethod
    def load(cls, path: Path) -> "VocabularySettings":
        tables = _read(path, {"vocabulary"})
        try:
            return cls(**tables.get("vocabulary", {}))
        except TypeError as exc:
            raise ValueError(f"invalid vocabulary configuration: {exc}") from exc
