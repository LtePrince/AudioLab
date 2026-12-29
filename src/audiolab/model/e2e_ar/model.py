"""Factor the next event into time given history, then action given time."""

import torch
from torch import Tensor, nn

from audiolab.config import EventARConfig
from audiolab.model.distributions import GapDistribution
from audiolab.model.encoder import build_encoder
from audiolab.types.datasets import EventVocabulary
from audiolab.types.models import AudioBatch, AudioMemory

from .decoder import DecodeCache, PrefixDecoder
from .event_head import EventHead
from .time_head import TimeHead


class EventAR(nn.Module):
    def __init__(self, config: EventARConfig, vocab_size: int):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        special = EventVocabulary.special_ids(vocab_size)
        self.eos = special["eos"]
        self.bos = special["bos"]
        self.unknown = special["unknown"]
        self.encoder = build_encoder(config)
        self.decoder = PrefixDecoder(config, vocab_size)
        self.time_head = TimeHead(config)
        self.event_head = EventHead(config, vocab_size)

    def encode(self, audio: AudioBatch) -> AudioMemory:
        return self.encoder(audio)

    @torch.no_grad()
    def create_cache(
        self, memory: AudioMemory, capacity: int, *, difficulty: Tensor | None = None
    ) -> DecodeCache:
        return self.decoder.init_cache(
            memory, capacity, self.event_head.evidence.project(memory.hidden), difficulty=difficulty
        )

    def decode_prefix(
        self,
        memory: AudioMemory,
        history: Tensor,
        history_times: Tensor,
        durations: Tensor,
        cache: DecodeCache | None = None,
        *,
        difficulty: Tensor | None = None,
    ) -> Tensor:
        return self.decoder(memory, history, history_times, durations, cache, difficulty=difficulty)

    def predict_time(self, hidden: Tensor) -> GapDistribution:
        return self.time_head(hidden)

    def score_event(
        self,
        hidden: Tensor,
        memory: AudioMemory,
        times: Tensor,
        remaining: Tensor,
        cache: DecodeCache | None = None,
    ) -> Tensor:
        return self.event_head(
            hidden, memory, times, remaining, cache.event_keys if cache is not None else None
        )

    def forward(
        self,
        audio: AudioBatch,
        history: Tensor,
        history_times: Tensor,
        target_times: Tensor,
        *,
        difficulty: Tensor | None = None,
    ) -> tuple[GapDistribution, Tensor]:
        memory = self.encode(audio)
        hidden = self.decode_prefix(
            memory, history, history_times, audio.durations, difficulty=difficulty
        )
        remaining = audio.durations[:, None] - history_times
        return self.predict_time(hidden), self.score_event(hidden, memory, target_times, remaining)
