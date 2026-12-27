"""Pack acoustic features into the format shared by training and inference."""

from collections.abc import Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from audiolab.types.models import AcousticFeatures, AudioBatch


def batch_audio(features: Sequence[AcousticFeatures]) -> AudioBatch:
    if not features:
        raise ValueError("Cannot collate an empty batch")
    if any(not len(x.times) or len(x.times) != len(x.mel) for x in features):
        raise ValueError("Each frame must have a time anchor")
    lengths = torch.tensor([len(x.mel) for x in features])
    mel = pad_sequence([x.mel for x in features], batch_first=True)
    times = pad_sequence([x.times for x in features], batch_first=True)
    mask = torch.arange(mel.size(1))[None, :] < lengths[:, None]
    durations = torch.tensor([x.duration for x in features], dtype=torch.float64)
    return AudioBatch(mel, times, mask, durations)
