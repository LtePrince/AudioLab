"""Layer normalization with one externally supplied affine transform per chart."""

from torch import Tensor, nn


class AdaLN(nn.LayerNorm):
    def __init__(self, dim: int):
        super().__init__(dim, elementwise_affine=False)

    def forward(self, x: Tensor, modulation: Tensor) -> Tensor:
        scale, shift = modulation.chunk(2, dim=-1)
        return super().forward(x) * (1 + scale) + shift
