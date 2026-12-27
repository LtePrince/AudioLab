"""Frame anchors use the center of the analysis window in recording seconds."""

import math

import torch

from audiolab.config.audio import MelSettings


def frame_count(duration: float, settings: MelSettings) -> int:
    # Round up on the same seconds clock as frame_times. Multiplication alone
    # can overshoot an exact hop boundary by one floating-point unit.
    samples = math.floor(duration * settings.sample_rate)
    if samples / settings.sample_rate < duration:
        samples += 1
    if settings.center:
        return max(1, (samples + settings.hop - 1) // settings.hop)
    return 1 + max(0, samples - settings.fft_size) // settings.hop


def frame_times(n: int, duration: float, settings: MelSettings):
    offset = 0 if settings.center else settings.fft_size // 2
    t = (torch.arange(n, dtype=torch.float64) * settings.hop + offset) / settings.sample_rate
    valid = t[t < duration]
    # A very short uncentred clip is zero padded into a single frame.
    return valid if len(valid) else t.new_tensor([duration / 2])
