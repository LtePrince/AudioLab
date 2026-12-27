from collections.abc import Sequence

from audiolab.model.frontend import batch_audio
from audiolab.types.models import AudioBatch
from audiolab.types.training import AudioSample


def collate_audio(rows: Sequence[AudioSample]) -> AudioBatch:
    return batch_audio([row.audio for row in rows])
