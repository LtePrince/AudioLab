"""Attention for irregular query/key sequences with signed physical time bias."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audiolab.config import EventARConfig


@dataclass(frozen=True, slots=True)
class KV:
    keys: Tensor
    values: Tensor

    def write_step(self, step: int, source: "KV") -> "KV":
        """Write a single projected history item and expose only the valid prefix."""
        self.keys[:, :, step : step + 1].copy_(source.keys)
        self.values[:, :, step : step + 1].copy_(source.values)
        return KV(self.keys[:, :, : step + 1], self.values[:, :, : step + 1])


class TemporalAttention(nn.Module):
    """Bias buckets are finer near zero and logarithmic over long rests."""

    radius = 128
    score_budget = 2**21

    def __init__(self, config: EventARConfig):
        super().__init__()
        self.heads = config.heads
        self.dropout = config.dropout
        self.query = nn.Linear(config.dim, config.dim)
        self.kv = nn.Linear(config.dim, 2 * config.dim)
        self.out = nn.Linear(config.dim, config.dim)
        self.relative_bias = nn.Embedding(self.radius * 2 + 1, self.heads)
        # Initialize a range from local to global heads without a hard window.
        with torch.no_grad():
            distances = torch.arange(-self.radius, self.radius + 1).abs()
            self.relative_bias.weight.copy_(
                -distances[:, None] * torch.linspace(0.1, 0, self.heads)
            )

    def _split(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def project(self, inputs: Tensor) -> KV:
        k, v = self.kv(inputs).chunk(2, -1)
        return KV(self._split(k), self._split(v))

    def _chunk(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        qtime: Tensor,
        ktime: Tensor,
        valid: Tensor | None,
        first: int | None,
    ) -> Tensor:
        delta = (ktime[:, None] - qtime[:, :, None]).float()
        bucket = (
            (torch.log1p(delta.abs() * 1000) * (6 / math.log(2))).round().clamp_max(self.radius)
        )
        signed = (bucket * delta.sign()).long() + self.radius
        bias = self.relative_bias(signed).permute(0, 3, 1, 2).to(q.dtype)
        if valid is not None:
            bias = bias.masked_fill(~valid[:, None, None, :], -torch.inf)
        if first is not None:
            # Index causality still holds when BOS and the first note share t=0.
            columns = torch.arange(k.shape[2], device=k.device)
            rows = columns[first : first + q.shape[2]]
            bias = bias.masked_fill(columns[None, :] > rows[:, None], -torch.inf)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0
        )

    def forward(
        self,
        hidden: Tensor,
        source: KV,
        query_times: Tensor,
        key_times: Tensor,
        *,
        valid: Tensor | None = None,
        causal: bool = False,
    ) -> Tensor:
        q = self._split(self.query(hidden))
        batch, heads, steps, _ = q.shape
        keys = source.keys.size(2)
        size = max(1, self.score_budget // (batch * heads * keys))
        output = []
        for start in range(0, steps, size):
            limit = start + size
            first = keys - steps + start if causal else None
            args = (
                q[:, :, start:limit],
                source.keys,
                source.values,
                query_times[:, start:limit],
                key_times,
                valid,
                first,
            )
            if size < steps and torch.is_grad_enabled():
                output.append(checkpoint(self._chunk, *args, use_reentrant=False))
            else:
                output.append(self._chunk(*args))
        merged = torch.cat(output, dim=2).transpose(1, 2).flatten(-2)
        return self.out(merged)
