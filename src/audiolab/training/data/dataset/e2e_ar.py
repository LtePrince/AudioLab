from audiolab.model.tokenizer import EventTokenizer
from audiolab.types.charts import advance_holds
from audiolab.types.training import EventARSample

from .base import BaseDataset


class EventARDataset(BaseDataset[EventARSample]):
    def __init__(self, *args, tokenizer: EventTokenizer, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer

    def __getitem__(self, index):
        track, audio, chart = self._pair(index)
        held = frozenset()
        can_stop = [True]
        attacks = []
        # Even an unseen chord can open or close a hold. Preserve these labels
        # before collapsing it to UNK. They are never additional prefix inputs.
        for event in chart.events:
            held = advance_holds(held, event.actions)
            can_stop.append(not held)
            attacks.append(event.has_attack)
        ids = self.tokenizer.encode(chart.events)
        return EventARSample(
            audio,
            ids,
            tuple(e.time for e in chart.events),
            tuple(i != self.tokenizer.unknown for i in ids),
            tuple(attacks),
            tuple(can_stop),
            difficulty=track.difficulty,
        )
