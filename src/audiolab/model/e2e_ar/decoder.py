"""Causal event prefix decoder. All mutable state is local to a request."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from audiolab.config import EventARConfig
from audiolab.model.conditioning import AdaLN, DifficultyEmbedding
from audiolab.types.models import AudioMemory, BlockModulation

from .attention import KV, TemporalAttention
from .embedding import EventEmbedding


@dataclass(slots=True)
class DecodeCache:
    times: Tensor
    history: tuple[KV, ...]
    audio: tuple[KV, ...]
    event_keys: KV
    modulation: tuple[BlockModulation, ...] | None = None
    size: int = 0


class DecoderBlock(nn.Module):
    def __init__(self, config: EventARConfig):
        super().__init__()
        d = config.dim
        norm = AdaLN if config.requires_difficulty else nn.LayerNorm
        self.self_norm = norm(d)
        self.self_attention = TemporalAttention(config)
        self.cross_norm = norm(d)
        self.cross_attention = TemporalAttention(config)
        self.drop = nn.Dropout(config.dropout)
        # Unconditional snapshots store the FFN pre-norm at mlp.0. The conditional
        # pre-norm takes a second input and therefore runs outside Sequential.
        self.ff_norm = AdaLN(d) if config.requires_difficulty else None
        self.mlp = nn.Sequential(
            nn.Identity() if config.requires_difficulty else nn.LayerNorm(d),
            nn.Linear(d, d * 4),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d * 4, d),
            nn.Dropout(config.dropout),
        )
        self.modulation = None
        if config.requires_difficulty:
            self.modulation = nn.Linear(config.difficulty_dim, 6 * d)
            nn.init.zeros_(self.modulation.weight)
            nn.init.zeros_(self.modulation.bias)

    def condition(self, embedding: Tensor) -> BlockModulation:
        affine = self.modulation(embedding).unsqueeze(1)
        return BlockModulation(*affine.chunk(3, dim=-1))

    def forward(
        self,
        x: Tensor,
        times: Tensor,
        all_times: Tensor,
        memory: AudioMemory,
        history: KV | None,
        audio: KV | None,
        modulation: BlockModulation | None = None,
    ) -> Tensor:
        normalized = (
            self.self_norm(x)
            if modulation is None
            else self.self_norm(x, modulation.self_attention)
        )
        current = self.self_attention.project(normalized)
        if history is not None:
            current = history.write_step(all_times.size(1) - 1, current)
        update = self.self_attention(normalized, current, times, all_times, causal=True)
        x = x + self.drop(update)
        keys = self.cross_attention.project(memory.hidden) if audio is None else audio
        query = (
            self.cross_norm(x)
            if modulation is None
            else self.cross_norm(x, modulation.cross_attention)
        )
        x = x + self.drop(
            self.cross_attention(query, keys, times, memory.seconds, valid=memory.valid)
        )
        features = x if modulation is None else self.ff_norm(x, modulation.feed_forward)
        return x + self.mlp(features)


class PrefixDecoder(nn.Module):
    def __init__(self, config: EventARConfig, vocab_size: int):
        super().__init__()
        self.heads = config.heads
        self.embedding = EventEmbedding(vocab_size, config.dim)
        self.clock = nn.Sequential(
            nn.Linear(3, config.dim), nn.SiLU(), nn.Linear(config.dim, config.dim)
        )
        self.layers = nn.ModuleList(DecoderBlock(config) for _ in range(config.decoder_layers))
        self.norm = nn.LayerNorm(config.dim)
        self.difficulty = (
            DifficultyEmbedding(config.difficulty_dim) if config.requires_difficulty else None
        )

    def _modulations(
        self, difficulty: Tensor | None, batch_size: int
    ) -> tuple[BlockModulation, ...] | None:
        if self.difficulty is None:
            if difficulty is not None:
                raise ValueError("This decoder does not support difficulty")
            return None
        if difficulty is None or difficulty.shape != (batch_size,):
            raise ValueError("Expected one difficulty per chart with shape [batch]")
        embedding = self.difficulty(difficulty)
        return tuple(layer.condition(embedding) for layer in self.layers)

    def init_cache(
        self,
        memory: AudioMemory,
        capacity: int,
        event_keys: KV,
        *,
        difficulty: Tensor | None = None,
    ) -> DecodeCache:
        if capacity < 1:
            raise ValueError("Empty decoding cache")
        size, _, width = memory.hidden.shape
        shape = (size, self.heads, capacity, width // self.heads)
        return DecodeCache(
            modulation=self._modulations(difficulty, size),
            times=memory.seconds.new_empty((size, capacity)),
            history=tuple(
                KV(memory.hidden.new_empty(shape), memory.hidden.new_empty(shape))
                for _ in self.layers
            ),
            audio=tuple(block.cross_attention.project(memory.hidden) for block in self.layers),
            event_keys=event_keys,
        )

    def forward(
        self,
        memory: AudioMemory,
        ids: Tensor,
        times: Tensor,
        durations: Tensor,
        cache: DecodeCache | None = None,
        *,
        difficulty: Tensor | None = None,
    ) -> Tensor:
        if cache is None:
            modulation = self._modulations(difficulty, ids.size(0))
            all_times = times
            previous = torch.cat((torch.zeros_like(times[:, :1]), times[:, :-1]), 1)
        else:
            if difficulty is not None:
                raise ValueError("Set difficulty when creating the decoding cache")
            modulation = cache.modulation
            if (
                self.training
                or torch.is_grad_enabled()
                or ids.size(1) != 1
                or cache.size >= cache.times.size(1)
            ):
                raise ValueError("Cached steps require eval mode, no gradients and one free slot")
            index = cache.size
            previous = cache.times[:, index - 1 : index] if index else torch.zeros_like(times)
            cache.times[:, index : index + 1].copy_(times)
            all_times = cache.times[:, : index + 1]
            cache.size += 1
        clock = torch.stack((times - previous, times, durations[:, None] - times), -1)
        x = self.embedding(ids) + self.clock(clock.clamp_min(0.0).float().log1p())
        for j, layer in enumerate(self.layers):
            x = layer(
                x,
                times,
                all_times,
                memory,
                cache.history[j] if cache is not None else None,
                cache.audio[j] if cache is not None else None,
                modulation[j] if modulation is not None else None,
            )
        return self.norm(x)
