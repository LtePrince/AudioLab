"""Per-chart modulation shared by all positions of a decoder block."""

from typing import NamedTuple

from torch import Tensor


class BlockModulation(NamedTuple):
    # Each field holds [batch, 1, 2 * dim] scale and shift, in that order.
    self_attention: Tensor
    cross_attention: Tensor
    feed_forward: Tensor
