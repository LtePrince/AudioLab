"""Model-independent experiment identity for comparisons."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvaluationProtocol:
    metrics_version: str
    generation_version: int
    dataset: str
    split: str
    mode: str
    task: str
    evaluation: dict
    decode: dict
    seeds: tuple[int, ...]
    selection: tuple[str, ...]
    audio_selection: tuple[str, ...]
    teacher_selection: tuple[str, ...]
    teacher_version: int | None
    ablation_version: int | None
