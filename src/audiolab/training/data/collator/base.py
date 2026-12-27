from abc import ABC, abstractmethod
from collections.abc import Sequence

from audiolab.types.models import AudioBatch

from .audio import collate_audio


class ChartCollator[S, B](ABC):
    def __call__(self, rows: Sequence[S]) -> B:
        return self.assemble(rows, collate_audio(rows))

    @abstractmethod
    def assemble(self, rows: Sequence[S], audio: AudioBatch) -> B: ...
