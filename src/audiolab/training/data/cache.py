"""Each worker keeps its own cache of unaugmented features for one extractor."""

from collections import OrderedDict

from audiolab.types.models import AcousticFeatures


def _size(audio: AcousticFeatures) -> int:
    return audio.mel.nbytes + audio.times.nbytes


class FeatureCache:
    def __init__(self, limit_bytes: int):
        self._entries: OrderedDict[str, AcousticFeatures] = OrderedDict()
        self._limit = limit_bytes
        self._bytes = 0

    def get(self, audio_hash: str) -> AcousticFeatures | None:
        entry = self._entries.get(audio_hash)
        if entry is not None:
            self._entries.move_to_end(audio_hash)
        return entry

    def put(self, audio_hash: str, audio: AcousticFeatures) -> None:
        size = _size(audio)
        if size > self._limit:
            return
        if audio_hash in self._entries:
            self._bytes -= _size(self._entries.pop(audio_hash))
        while self._bytes + size > self._limit:
            self._bytes -= _size(self._entries.popitem(last=False)[1])
        self._entries[audio_hash] = audio
        self._bytes += size
