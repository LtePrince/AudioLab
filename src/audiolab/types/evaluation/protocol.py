"""Model-independent experiment identity for comparisons."""

from dataclasses import asdict, dataclass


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
    target_difficulties: dict[str, float] | None = None

    def as_dict(self) -> dict:
        # Retain the original protocol ID for unconditioned checkpoints.
        values = asdict(self)
        if self.target_difficulties is None:
            del values["target_difficulties"]
        return values
