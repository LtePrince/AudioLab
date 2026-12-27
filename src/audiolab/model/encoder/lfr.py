"""Low frame rate features. Each stack keeps the timestamp of its anchor frame."""

from torch import nn
from torch.nn import functional as F

from audiolab.config import EncoderConfig
from audiolab.types.models import AudioBatch, AudioMemory


class LFR(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.stack, self.stride = config.stack, config.stride
        self.project = nn.Linear(config.stack * config.n_mels, config.dim)

    def forward(self, audio: AudioBatch) -> AudioMemory:
        left = (self.stack - 1) // 2
        mel = audio.mel.masked_fill(~audio.mask[..., None], 0)
        # Even stacks include an extra frame of future context.
        padded = F.pad(mel, (0, 0, left, self.stack - 1 - left))
        frames = padded.unfold(1, self.stack, self.stride).movedim(-1, 2)
        valid = audio.mask[:, :: self.stride]
        seconds = audio.times[:, :: self.stride].masked_fill(~valid, 0)
        hidden = self.project(frames.flatten(2)).masked_fill(~valid[..., None], 0)
        return AudioMemory(hidden, seconds, valid)
