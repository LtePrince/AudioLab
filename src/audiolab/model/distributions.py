"""Continuous event intervals in seconds, conditional on fitting in the recording."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class GapDistribution:
    """A mixture conditioned as a whole on 0 < gap <= remaining.

    The last axis indexes the Gaussian components in log seconds. Clock arithmetic,
    especially the normalization in the far left tail, is done in float64.
    """

    logits: Tensor
    location: Tensor
    scale: Tensor

    def _z(self, log_seconds: Tensor) -> Tensor:
        return (log_seconds.double().unsqueeze(-1) - self.location.double()) / self.scale.double()

    def _log_mass(self, log_seconds: Tensor) -> Tensor:
        # The common softmax denominator cancels in all three methods.
        return torch.logsumexp(
            self.logits.double() + torch.special.log_ndtr(self._z(log_seconds)), -1
        )

    def log_prob(self, seconds: Tensor, remaining: Tensor) -> Tensor:
        """Log density per second. Intervals outside the support have zero density."""
        valid = (seconds > 0) & (seconds <= remaining)
        log_gap = seconds.double().masked_fill(~valid, 1).log()
        log_end = remaining.double().masked_fill(remaining <= 0, 1).log()
        component = (
            self.logits.double() - self.scale.double().log() - 0.5 * self._z(log_gap).square()
        )
        log_pdf = torch.logsumexp(component, -1) - log_gap - 0.5 * math.log(2 * math.pi)
        return (log_pdf - self._log_mass(log_end)).masked_fill(~valid, -torch.inf)

    def cdf(self, seconds: Tensor, remaining: Tensor) -> Tensor:
        """Probability mass up to a cutoff. Handles both ends without log(0)."""
        log_end = remaining.double().masked_fill(remaining <= 0, 1).log()
        log_gap = seconds.double().masked_fill(seconds <= 0, 1).log()
        value = (self._log_mass(log_gap) - self._log_mass(log_end)).clamp_max(0).exp()
        return value.masked_fill(seconds >= remaining, 1).masked_fill(seconds <= 0, 0)

    @torch.no_grad()
    def icdf(self, probability: Tensor, remaining: Tensor) -> Tensor:
        """Invert the conditional mixture in log time, including far-tail truncation."""
        if not torch.isfinite(remaining).all() or (remaining <= 0).any():
            raise ValueError("An interval requires a positive finite upper bound")
        if not ((probability >= 0) & (probability <= 1)).all():
            raise ValueError("Quantile must be in [0,1]")
        high = remaining.double().log()
        goal = self._log_mass(high) + probability.double().log()
        low = torch.full_like(goal, math.log(torch.finfo(torch.float64).tiny))
        # Even a full float64 exponent range is narrowed to < 6e-12 in log units.
        for _ in range(48):
            mid = (low + high) / 2
            left = self._log_mass(mid) >= goal
            low, high = torch.where(left, low, mid), torch.where(left, mid, high)
        answer = high.exp().minimum(remaining)
        return torch.where(probability == 1, remaining, answer).masked_fill(probability == 0, 0)

    def tempered(self, temperature: float) -> "GapDistribution":
        """Only mixture weights change with temperature."""
        return GapDistribution(self.logits / temperature, self.location, self.scale)
