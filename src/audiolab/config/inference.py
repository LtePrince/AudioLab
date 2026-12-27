from dataclasses import dataclass

from ._validation import check


@dataclass(frozen=True)
class DecodeConfig:
    max_events: int = 4096
    sample: bool = False
    sample_time: bool = True  # AR clock draws are independent of token sampling.
    seed: int = 42
    temperature: float = 1.0
    onset_threshold: float = 0.5
    min_gap: float = 0.025
    action_threshold: float = 0.5
    quantile: float = 0.5

    def __post_init__(self):
        check(
            self,
            positive=("max_events", "temperature"),
            probability=("onset_threshold", "action_threshold"),
            nonnegative=("min_gap",),
        )
        if not 0 < self.quantile < 1 or not 0 <= self.seed < 2**63:
            raise ValueError("Invalid quantile or decoding seed")
