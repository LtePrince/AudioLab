"""Positive time intervals from BOS or the previous chart event."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from audiolab.config import EventARConfig
from audiolab.model.distributions import GapDistribution


class TimeHead(nn.Module):
    def __init__(self, config: EventARConfig):
        super().__init__()
        k = config.mixtures
        self.project = nn.Linear(config.dim, 3 * k)
        with torch.no_grad():
            self.project.bias[k : 2 * k].copy_(torch.linspace(math.log(0.05), 0, k))

    def forward(self, hidden: Tensor) -> GapDistribution:
        raw = self.project(hidden).float()
        weights, mu, spread = raw.chunk(3, -1)
        # Prevent arbitrarily sharp spikes at a component's median.
        sigma = F.softplus(spread) + F.softplus(math.log(0.001) - mu) + 1e-5
        return GapDistribution(weights, mu, sigma)
