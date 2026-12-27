"""The EOS probability depends on the prefix. Only chart actions use the proposed time."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from audiolab.config import EventARConfig
from audiolab.types.models import AudioMemory

from .attention import KV, TemporalAttention


class EventHead(nn.Module):
    def __init__(self, config: EventARConfig, vocab_size: int):
        super().__init__()
        self.evidence = TemporalAttention(config)
        self.classifier = nn.Sequential(nn.LayerNorm(config.dim), nn.Linear(config.dim, vocab_size))
        self.eos = nn.Linear(config.dim, 1)
        self.eos_slope = nn.Parameter(torch.tensor(-1.0))
        nn.init.constant_(self.eos.bias, -4.0)

    def forward(
        self,
        hidden: Tensor,
        memory: AudioMemory,
        times: Tensor,
        remaining: Tensor,
        keys: KV | None = None,
    ) -> Tensor:
        """Return log probabilities over V action words followed by the EOS token."""
        # Use time left at the prefix, never a padded target time, to predict EOS.
        end = self.eos(hidden).float()
        end = end + self.eos_slope * remaining.float().clamp_min(1e-9).log().unsqueeze(-1)
        source = self.evidence.project(memory.hidden) if keys is None else keys
        evidence = self.evidence(hidden, source, times, memory.seconds, valid=memory.valid)
        actions = F.log_softmax(self.classifier(hidden + evidence).float(), dim=-1)
        # P(word) = P(continue) * P(word | continue, time).
        return torch.cat((F.logsigmoid(-end) + actions, F.logsigmoid(end)), dim=-1)
