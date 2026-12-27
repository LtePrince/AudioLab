"""Configuration shared by model audio frontends and training recipes."""

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MelSettings:
    sample_rate: int = 22050
    window: int = 2048
    hop: int = 256
    n_mels: int = 80
    n_fft: int | None = None
    low_hz: float = 0.0
    high_hz: float | None = None
    center: bool = True
    scale: str = "slaney"
    norm: str = "slaney"
    power: float = 2.0
    log_floor: float = 1e-10

    @property
    def fft_size(self) -> int:
        return self.n_fft if self.n_fft is not None else self.window

    def __post_init__(self):
        dims = (self.sample_rate, self.window, self.hop, self.n_mels, self.fft_size)
        if any(type(n) is not int or n <= 0 for n in dims):
            raise ValueError("Audio dimensions must be positive integers")
        if (
            not self.hop <= self.window <= self.fft_size
            or self.fft_size % 2
            or self.window < 16
            or self.n_mels > self.fft_size // 2 + 1
        ):
            raise ValueError("Expected hop <= window <= even FFT size and enough FFT bins")
        if (
            not 0
            <= self.low_hz
            < (self.high_hz if self.high_hz is not None else self.sample_rate / 2)
            <= self.sample_rate / 2
        ):
            raise ValueError("Invalid Mel frequency range")
        if (
            type(self.center) is not bool
            or self.norm not in {"none", "slaney"}
            or self.scale not in {"htk", "slaney"}
        ):
            raise ValueError("Invalid spectral convention")
        if any(not math.isfinite(n) or n <= 0 for n in (self.power, self.log_floor)):
            raise ValueError("Spectrum power and floor must be positive and finite")


AudioConfig = MelSettings
