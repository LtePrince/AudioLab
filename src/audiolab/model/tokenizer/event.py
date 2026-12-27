"""A polyphonic action multiset is a single token."""

from collections.abc import Iterable
from operator import index

from audiolab.types.charts import Event, Word
from audiolab.types.datasets import EventVocabulary

from .base import BaseTokenizer


class EventTokenizer(BaseTokenizer[Event, Word]):
    def __init__(self, vocab: EventVocabulary):
        self.vocab = vocab
        self._lookup = {w: i for i, w in enumerate(vocab.entries)}
        special = vocab.special
        self.eos = special["eos"]
        self.bos = special["bos"]
        self.unknown = special["unknown"]

    def __len__(self):
        return len(self.vocab)

    def encode(self, events: Iterable[Event]) -> tuple[int, ...]:
        return tuple(self._lookup.get(e.actions, self.unknown) for e in events)

    def decode(self, token_ids: Iterable[int]) -> tuple[Word, ...]:
        ids = tuple(index(t) for t in token_ids)
        if any(i < 0 or i >= len(self.vocab) for i in ids):
            raise ValueError("only observed event IDs decode to chart actions")
        return tuple(self.vocab.entries[i] for i in ids)
