"""Deterministic log Mel features. No label or model dependency."""

from pathlib import Path

import torch
from torchaudio.transforms import MelSpectrogram

from audiolab.config.audio import MelSettings
from audiolab.types.models import AcousticFeatures, Audio

from .frames import frame_count, frame_times
from .waveform import read_audio


class LogMelExtractor:
    def __init__(self, settings: MelSettings):
        self.settings = settings
        self.transform = MelSpectrogram(
            sample_rate=settings.sample_rate,
            n_fft=settings.fft_size,
            win_length=settings.window,
            hop_length=settings.hop,
            n_mels=settings.n_mels,
            f_min=settings.low_hz,
            f_max=settings.high_hz,
            mel_scale=settings.scale,
            norm=None if settings.norm == "none" else settings.norm,
            power=settings.power,
            center=settings.center,
            pad_mode="constant",
        )

    @property
    def sample_rate(self) -> int:
        return self.settings.sample_rate

    def frame_count(self, duration: float) -> int:
        return frame_count(duration, self.settings)

    def __call__(self, audio: Audio) -> AcousticFeatures:
        cfg = self.settings
        if audio.sample_rate != cfg.sample_rate:
            raise ValueError("Unexpected sample rate")
        x = audio.samples
        if not cfg.center and x.numel() < cfg.fft_size:
            x = torch.nn.functional.pad(x, (0, cfg.fft_size - x.numel()))
        powers = self.transform(x).T
        seconds = frame_times(len(powers), audio.duration, cfg)
        mel = powers[: len(seconds)].clamp_min(cfg.log_floor).log10().contiguous()
        if not torch.isfinite(mel).all():
            raise ValueError("Nonfinite Mel spectrum")
        return AcousticFeatures(mel, seconds, audio.duration)

    def from_path(self, path: Path) -> AcousticFeatures:
        return self(read_audio(path, self.sample_rate))
