"""Decode, downmix and resample a recording on its original time axis."""

import math
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly

from audiolab.types.models import Audio


def read_audio(path: Path, sample_rate: int) -> Audio:
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(data):
        raise ValueError("Empty recording")
    samples = data.mean(1)
    if rate != sample_rate:
        g = math.gcd(sample_rate, rate)
        samples = resample_poly(samples, sample_rate // g, rate // g)
    waveform = torch.from_numpy(samples.copy())
    duration = len(data) / rate
    if not torch.isfinite(waveform).all():
        raise ValueError("Nonfinite waveform")
    return Audio(waveform, sample_rate, duration)
