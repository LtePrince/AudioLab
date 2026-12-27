from dataclasses import dataclass

from ._validation import check


@dataclass(frozen=True)
class LoaderConfig:
    batch_size: int = 1
    workers: int = 0
    prefetch: int = 2
    bucket_size: int = 16
    max_frames: int = 0
    max_events: int = 0
    max_cells: int = 1000000
    cache_mb: int = 0
    speed_jitter: float = 0.0
    cue_tolerance: float = 0.05

    def __post_init__(self):
        check(
            self,
            positive=("batch_size", "prefetch", "bucket_size", "max_cells"),
            nonnegative=("workers", "cache_mb", "max_events", "max_frames", "cue_tolerance"),
        )
        if not 0 <= self.speed_jitter < 0.5:
            raise ValueError("speed_jitter must be in [0,.5)")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    epochs: int = 50
    lr: float = 3e-4
    weight_decay: float = 0.01
    clip_grad: float = 1.0
    freeze_encoder: bool = False
    save_every: int = 5
    validate_every: int = 1
    # Zero disables free generation during training.
    benchmark_every: int = 0

    def __post_init__(self):
        check(
            self,
            positive=("epochs", "lr", "clip_grad", "save_every"),
            nonnegative=("weight_decay", "validate_every", "benchmark_every"),
        )
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed is outside uint32")


@dataclass(frozen=True)
class LossConfig:
    stage: str = "joint"
    history_noise: float = 0.0
    skip_weight: float = 0.0
    lookahead: int = 4
    skip_tolerance: float = 0.025

    def __post_init__(self):
        check(
            self,
            positive=("lookahead",),
            nonnegative=("history_noise", "skip_weight", "skip_tolerance"),
        )
        if self.stage not in {"ar", "joint", "planner", "arranger"}:
            raise ValueError("Invalid task")
