"""Causal 4K action counts and hold lengths conditioned on an explicit onset clock."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from audiolab.config import TwoStageConfig
from audiolab.model.encoder import interpolate
from audiolab.types.models import Arrangement, AudioMemory

type Cache = tuple[Tensor, Tensor]
type WindowCache = tuple[Cache, ...]


def history_features(counts: Tensor, lengths: Tensor) -> Tensor:
    return torch.cat((counts.flatten(-2), lengths), -1).log1p()


class ArrangerBlock(nn.Module):
    def __init__(self, config: TwoStageConfig):
        super().__init__()
        d = config.dim
        self.heads = config.heads
        self.norm = nn.LayerNorm(d)
        self.project = nn.Linear(d, 3 * d)
        self.mix = nn.Sequential(nn.Linear(d, d), nn.Dropout(config.dropout))
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * 4),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(4 * d, d),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: Tensor, previous: Cache | None) -> tuple[Tensor, Cache]:
        batch, n, width = x.shape
        qkv = self.project(self.norm(x)).view(batch, n, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if previous is not None:
            if n != 1:
                raise ValueError("Cached arranger steps require exactly one onset")
            k = torch.cat((previous[0], k), 2)
            v = torch.cat((previous[1], v), 2)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=previous is None)
        x = x + self.mix(attention.transpose(1, 2).reshape(batch, n, width))
        return x + self.ff(x), (k, v)


class Arranger(nn.Module):
    def __init__(self, config: TwoStageConfig):
        super().__init__()
        self.context = config.context
        self.condition = nn.Linear(config.dim + 5, config.dim)
        self.history = nn.Linear(20, config.dim)
        self.positions = nn.Embedding(self.context, config.dim)
        self.layers = nn.ModuleList(ArrangerBlock(config) for _ in range(config.decoder_layers))
        self.norm = nn.LayerNorm(config.dim)
        self.readout = nn.Linear(config.dim, 32)
        with torch.no_grad():
            self.readout.bias[:16].fill_(-2.0)
            self.readout.bias[16:28].fill_(-3.0)

    def cues(self, memory: AudioMemory, times: Tensor, durations: Tensor) -> Tensor:
        """Both neighbors are available because the entire plan precedes arrangement."""
        audio, distances = interpolate(memory, times)
        gaps = torch.diff(times, prepend=torch.zeros_like(times[:, :1]), append=durations[:, None])
        clock = torch.stack(
            (gaps[:, :-1].log1p(), gaps[:, 1:].log1p(), times / durations[:, None]), -1
        )
        return self.condition(torch.cat((audio, distances, clock.to(audio.dtype)), -1))

    def forward(
        self, cues: Tensor, previous: Tensor, cache: WindowCache | None = None
    ) -> tuple[Arrangement, WindowCache]:
        start = 0 if cache is None else cache[0][0].shape[2]
        if start + cues.size(1) > self.context:
            raise ValueError("Reset the arranger cache at each context boundary")
        indices = torch.arange(start, start + cues.size(1), device=cues.device)
        x = cues + self.history(previous) + self.positions(indices)
        updated = []
        for i, block in enumerate(self.layers):
            x, keys = block(x, None if cache is None else cache[i])
            updated.append(keys)
        present, repeat, length = self.readout(self.norm(x)).split((16, 12, 4), -1)
        return Arrangement(
            present.unflatten(-1, (4, 4)), repeat.unflatten(-1, (4, 3)), length
        ), tuple(updated)

    def teacher(self, cues: Tensor, previous: Tensor) -> Arrangement:
        """Process windows in parallel. History is shifted once before windowing."""
        batch, steps, _ = cues.shape
        size = min(steps, self.context)
        padding = (-steps) % size

        def windows(x):
            return F.pad(x, (0, 0, 0, padding)).reshape(-1, size, x.shape[-1])

        output, _ = self(windows(cues), windows(previous))

        def unpack(x):
            return x.reshape(batch, steps + padding, *x.shape[2:])[:, :steps]

        return Arrangement(
            unpack(output.present), unpack(output.log_extra), unpack(output.log_length)
        )
