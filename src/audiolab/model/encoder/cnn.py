"""Masked residual convolutions, anchored at the center of a symmetric kernel."""

from torch import nn

from audiolab.config import EncoderConfig
from audiolab.types.models import AudioBatch, AudioMemory


class CNN(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        d = config.dim
        self.stride = config.stride
        self.input = nn.Conv1d(config.n_mels, d, 5, padding=2)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(d, d, 3, dilation=spacing, padding=spacing, groups=d),
                nn.GELU(),
                nn.Conv1d(d, d, 1),
            )
            for spacing in (1, 2, 4)
        )

    def forward(self, audio: AudioBatch) -> AudioMemory:
        padding = ~audio.mask[:, None, :]
        features = self.input(audio.mel.transpose(1, 2).masked_fill(padding, 0))
        for block in self.blocks:
            # Remove convolutional bias in padding before a neighbor can see it.
            features = features + block(features.masked_fill(padding, 0))
        valid = audio.mask[:, :: self.stride]
        seconds = audio.times[:, :: self.stride].masked_fill(~valid, 0)
        hidden = features.masked_fill(padding, 0)[:, :, :: self.stride].transpose(1, 2)
        return AudioMemory(hidden, seconds, valid)
