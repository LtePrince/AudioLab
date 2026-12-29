"""Serializable report contracts consumed by the runner and exporters."""

from typing import NotRequired, TypedDict

from .result import Row


class _Totals(TypedDict):
    tracks: dict[str, Row]
    errors: dict[str, str]
    expected: int
    scored: int
    complete: bool
    macro: Row
    micro: Row
    support: dict[str, int]


class SeedResult(_Totals):
    details: dict[str, dict]


class BenchmarkReport(_Totals):
    task: str
    created: str
    metrics_version: str
    generation_version: int
    evaluation: dict
    decode: dict
    selection: tuple[str, ...]
    audio_selection: tuple[str, ...]
    teacher_selection: tuple[str, ...]
    teacher_version: int | None
    ablation_version: int | None
    seeds: tuple[int, ...]
    mismatched_tracks: dict[str, str]
    teacher_tracks: dict[str, dict]
    id: str
    sha256: str
    protocol_id: str
    profile: str
    dataset: str
    split: str
    mode: str
    full_split: bool
    seed_results: dict[str, SeedResult]
    stability: dict
    by_difficulty: dict
    difficulties: dict[str, float | None]
    target_difficulties: NotRequired[dict[str, float]]
    teacher_forcing: dict
