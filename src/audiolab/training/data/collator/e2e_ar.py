import torch
from torch.nn.utils.rnn import pad_sequence

from audiolab.types.training import EventARBatch, EventARSample

from .base import ChartCollator


class EventARCollator(ChartCollator[EventARSample, EventARBatch]):
    def __init__(self, bos: int, *, requires_difficulty: bool = False):
        self.bos = bos
        self.requires_difficulty = requires_difficulty

    def assemble(self, rows, audio):
        def pad(name, dtype=torch.bool, fill=0):
            return pad_sequence(
                [torch.tensor(getattr(x, name), dtype=dtype) for x in rows],
                batch_first=True,
                padding_value=fill,
            )

        ids = pad("event_ids", torch.long, self.bos)
        difficulty = None
        if self.requires_difficulty:
            ratings = [row.difficulty for row in rows]
            if None in ratings:
                raise ValueError("Expected a difficulty for each chart")
            difficulty = torch.tensor(ratings, dtype=torch.float32)
        valid = (
            torch.arange(ids.size(1))[None, :]
            < torch.tensor([len(x.event_ids) for x in rows])[:, None]
        )
        return EventARBatch(
            audio,
            ids,
            pad("event_times", torch.float64),
            valid,
            pad("known"),
            pad("has_attack"),
            pad("can_stop"),
            difficulty=difficulty,
        )
