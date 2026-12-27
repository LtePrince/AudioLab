"""The tokenizer operates only on symbols. Timing belongs to the sample."""

from abc import ABC, abstractmethod
from collections.abc import Iterable


class BaseTokenizer[EventT, WordT](ABC):
    @abstractmethod
    def encode(self, events: Iterable[EventT]) -> tuple[int, ...]: ...

    @abstractmethod
    def decode(self, token_ids: Iterable[int]) -> tuple[WordT, ...]: ...
