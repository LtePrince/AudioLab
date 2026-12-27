"""Typed boundaries between the audio front end, encoder and chart decoders."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, slots=True)
class AudioMemory:
    hidden: Tensor  # [batch, anchors, channels]
    seconds: Tensor  # [batch, anchors] float64
    valid: Tensor  # [batch, anchors] True at real anchors


@dataclass(frozen=True, slots=True)
class Plan:
    logits: Tensor  # [batch, cells]
    offsets: Tensor  # fraction within each cell
    valid: Tensor  # includes a cell for the exact endpoint


@dataclass(frozen=True, slots=True)
class Arrangement:
    present: Tensor  # [batch, onsets, 4, 4] Tap / Drag / Flick / Hold
    log_extra: Tensor  # [batch, onsets, 4, 3] Poisson log-rate, after the first contact
    log_length: Tensor  # [batch, onsets, 4] seconds in log space, one hold per lane
