from audiolab.types.training import AudioSample

from .base import BaseDataset


class AudioDataset(BaseDataset[AudioSample]):
    def __init__(self, *args, transform=None, **kwargs):
        if transform is not None:
            raise ValueError("Audio-only examples do not support paired transforms")
        super().__init__(*args, **kwargs)

    def __getitem__(self, index):
        return AudioSample(self._audio(self.tracks[index]))
