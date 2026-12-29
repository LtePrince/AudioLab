"""Encode a scalar chart rating using statistics stored with the model."""

import torch
from torch import Tensor, nn


class DifficultyEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.tensor(0.0))
        self.register_buffer("std", torch.tensor(1.0))
        self.mlp = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, difficulty: Tensor) -> Tensor:
        values = difficulty.to(dtype=self.mean.dtype)
        if not (torch.isfinite(values) & (values >= 0)).all():
            raise ValueError("Expected a finite, nonnegative difficulty per chart")
        normalized = (values - self.mean) / self.std
        return self.mlp(normalized[:, None])
