"""Random access to verified recordings and aligned labels in a frozen corpus."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Protocol

from torch.utils.data import Dataset

from audiolab.model.frontend import read_audio
from audiolab.types.charts import Chart, scale_chart
from audiolab.types.datasets import Track
from audiolab.types.models import AcousticFeatures, Audio
from audiolab.utils.datasets import read_chart, verify_audio

from ..cache import FeatureCache
from ..transforms import PairTransform


class FeatureExtractor(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def frame_count(self, duration: float) -> int: ...

    def __call__(self, audio: Audio) -> AcousticFeatures: ...


class BaseDataset[T](Dataset[T], ABC):
    def __init__(
        self,
        tracks: tuple[Track, ...],
        extractor: FeatureExtractor,
        *,
        transform: PairTransform | None = None,
        seed: int = 42,
        cache_bytes: int = 0,
    ):
        if transform is not None and any(row.split != "train" for row in tracks):
            raise ValueError("Only the training partition may be augmented")
        self.tracks = tracks
        self.extractor = extractor
        self.transform = transform
        self.seed = seed
        self.epoch = 0
        self._cache = FeatureCache(cache_bytes)
        self._verified: dict[Path, tuple] = {}

    def __len__(self):
        return len(self.tracks)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _key(self, track: Track) -> str:
        return f"{self.seed}/{self.epoch}/{track.id}"

    def output_duration(self, track: Track) -> float:
        if self.transform is None:
            return track.duration
        return self.transform.output_duration(
            track.duration, self.extractor.sample_rate, key=self._key(track)
        )

    def _verify(self, track: Track):
        stat = track.audio.stat()
        version = (stat.st_ino, stat.st_size, stat.st_mtime_ns, track.audio_hash)
        if self._verified.get(track.audio) != version:
            verify_audio(track)
            self._verified[track.audio] = version

    def _waveform(self, track: Track) -> Audio:
        audio = read_audio(track.audio, self.extractor.sample_rate)
        if abs(track.duration - audio.duration) > 1e-6:
            raise ValueError(f"Wrong recording duration: {track.id}")
        return audio

    def _audio(self, track: Track) -> AcousticFeatures:
        self._verify(track)
        cached = self._cache.get(track.audio_hash)
        if cached is not None:
            if abs(track.duration - cached.duration) > 1e-6:
                raise ValueError(f"Wrong recording duration: {track.id}")
            return cached
        features = self.extractor(self._waveform(track))
        self._cache.put(track.audio_hash, features)
        return features

    def _pair(self, index: int) -> tuple[Track, AcousticFeatures, Chart]:
        track = self.tracks[index]
        chart = read_chart(track)
        if self.transform is None:
            features = self._audio(track)
            return track, features, scale_chart(chart, features.duration)

        self._verify(track)
        audio = self._waveform(track)
        audio, chart = self.transform(
            audio, scale_chart(chart, audio.duration), key=self._key(track)
        )
        if chart.duration != audio.duration:
            raise ValueError(f"Transform left audio and chart out of sync: {track.id}")
        return track, self.extractor(audio), chart

    @abstractmethod
    def __getitem__(self, index: int) -> T: ...
