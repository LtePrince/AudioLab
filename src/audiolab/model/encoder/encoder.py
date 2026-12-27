"""Bidirectional context on physical-time audio anchors shared across tasks."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from audiolab.config import EncoderConfig
from audiolab.types.models import AudioBatch, AudioMemory

from .cnn import CNN
from .lfr import LFR


def interpolate(memory: AudioMemory, query: Tensor) -> tuple[Tensor, Tensor]:
    """Linear alignment on valid seconds. Clamp outside the first and last anchor."""
    timeline = memory.seconds.masked_fill(~memory.valid, torch.inf)
    upper = torch.searchsorted(timeline, query.contiguous(), right=True)
    last = memory.valid.sum(dim=1, keepdim=True) - 1
    lo = (upper - 1).clamp_min(0).minimum(last)
    hi = upper.minimum(last)
    t0, t1 = timeline.gather(1, lo), timeline.gather(1, hi)
    weight = ((query - t0) / (t1 - t0).clamp_min(1e-12)).clamp(0, 1)
    batch = torch.arange(len(query), device=query.device)[:, None]
    hidden = memory.hidden
    values = torch.lerp(hidden[batch, lo], hidden[batch, hi], weight[..., None].to(hidden.dtype))
    distances = torch.stack((query - t0, query - t1), -1)
    return values, (100 * distances).to(hidden.dtype)


class EncoderBlock(nn.Module):
    """Pre-LN with a broadcast key mask to avoid materializing T × T padding masks."""

    def __init__(self, config: EncoderConfig):
        super().__init__()
        d = config.dim
        self.heads = config.heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.output = nn.Linear(d, d)
        self.dropout = nn.Dropout(config.dropout)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(4 * d, d),
        )

    def forward(self, hidden: Tensor, valid: Tensor) -> Tensor:
        b, n, d = hidden.shape
        qkv = self.qkv(self.norm(hidden)).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=valid[:, None, None, :],
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        hidden = hidden + self.dropout(self.output(y.transpose(1, 2).reshape(b, n, d)))
        return hidden + self.dropout(self.mlp(hidden))


class AudioEncoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.frontend = {"cnn": CNN, "lfr": LFR}[config.encoder](config)
        self.input_norm = nn.LayerNorm(config.dim)
        self.blocks = nn.ModuleList(EncoderBlock(config) for _ in range(config.encoder_layers))
        self.final_norm = nn.LayerNorm(config.dim)
        periods = torch.logspace(math.log10(0.05), math.log10(600.0), (config.dim + 1) // 2)
        self.register_buffer("angular_frequency", 2 * math.pi / periods)

    def forward(self, audio: AudioBatch) -> AudioMemory:
        encoded = self.frontend(audio)
        phase = encoded.seconds[..., None].float() * self.angular_frequency
        position = torch.cat((phase.sin(), phase.cos()), -1)[..., : encoded.hidden.size(-1)]
        hidden = self.input_norm(encoded.hidden) + position.to(encoded.hidden.dtype)
        for block in self.blocks:
            hidden = block(hidden, encoded.valid)
        output = self.final_norm(hidden).masked_fill(~encoded.valid[..., None], 0)
        return AudioMemory(output, encoded.seconds, encoded.valid)


def build_encoder(config: EncoderConfig) -> AudioEncoder:
    return AudioEncoder(config)
