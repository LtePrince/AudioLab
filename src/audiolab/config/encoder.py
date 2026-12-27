from dataclasses import dataclass

from ._validation import check


@dataclass(frozen=True)
class EncoderConfig:
    encoder: str = "lfr"
    n_mels: int = 80
    dim: int = 128
    heads: int = 4
    encoder_layers: int = 3
    dropout: float = 0.1
    stack: int = 4
    stride: int = 2

    def __post_init__(self):
        check(self, positive=("n_mels", "dim", "heads", "encoder_layers", "stack", "stride"))
        if self.encoder not in {"cnn", "lfr"} or self.dim % self.heads or not 0 <= self.dropout < 1:
            raise ValueError("Check encoder, dimensions, and dropout")
