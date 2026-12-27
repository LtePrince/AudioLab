"""Training cues may be independent predictions. Reference attacks stay intact."""

import torch

from audiolab.types.charts import onset_times, to_notes
from audiolab.types.training import ArrangerSample
from audiolab.utils.charts import match_times
from audiolab.utils.constants import NOTE_KINDS

from .base import BaseDataset


class ArrangerDataset(BaseDataset[ArrangerSample]):
    def __init__(self, *args, tolerance=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.tolerance = tolerance
        sources = {t.onsets is None for t in self.tracks}
        if len(sources) > 1:
            raise ValueError("Cannot mix reference and predicted cue sources")

    def __getitem__(self, index):
        track, audio, chart = self._pair(index)
        attacks = onset_times(chart)
        cues = (
            attacks
            if track.onsets is None
            else tuple(
                min(audio.duration, t * audio.duration / track.duration) for t in track.onsets
            )
        )
        if any(
            not 0 <= t <= audio.duration or (i and t <= cues[i - 1]) for i, t in enumerate(cues)
        ):
            raise ValueError(f"Invalid cues for {track.id}")
        matched = (
            enumerate(range(len(cues)))
            if cues == attacks
            else match_times(attacks, cues, self.tolerance)
        )
        slots = {attacks[i]: j for i, j in matched}
        counts = torch.zeros(len(cues), 4, 4)
        lengths = torch.zeros(len(cues), 4)
        supervised = torch.zeros(len(cues), dtype=torch.bool)
        for note in to_notes(chart):
            if note.time not in slots:
                continue
            k = slots[note.time]
            supervised[k] = True
            counts[k, note.lane, NOTE_KINDS.index(note.kind)] += 1
            if note.end is not None:
                lengths[k, note.lane] = note.end - note.time
        return ArrangerSample(audio, attacks, cues, counts, lengths, supervised)
