"""An immutable ordered mapping, independent of the dataset and network."""

from dataclasses import dataclass

from audiolab.types.charts import Word, canonical_actions
from audiolab.utils.files import digest


@dataclass(frozen=True, slots=True)
class EventVocabulary:
    entries: tuple[Word, ...]
    counts: tuple[int, ...] = ()
    song_counts: tuple[int, ...] = ()
    theory_codes: tuple[int, ...] = ()

    def __post_init__(self):
        words = tuple(canonical_actions(w) for w in self.entries)
        if not words or len(words) != len(set(words)):
            raise ValueError("a vocabulary must contain distinct events")
        object.__setattr__(self, "entries", words)
        for name in ("counts", "song_counts", "theory_codes"):
            values = tuple(getattr(self, name))
            if values and (
                len(values) != len(words) or any(type(x) is not int or x < 1 for x in values)
            ):
                raise ValueError(f"invalid vocabulary {name}")
            object.__setattr__(self, name, values)
        if len(set(self.theory_codes)) != len(self.theory_codes):
            raise ValueError("ambiguous theoretical codes")

    def __len__(self):
        return len(self.entries)

    @staticmethod
    def special_ids(vocab_size: int) -> dict[str, int]:
        """EOS follows the event classes. BOS and unknown are input-only IDs."""
        return {"eos": vocab_size, "bos": vocab_size + 1, "unknown": vocab_size + 2}

    @property
    def special(self) -> dict[str, int]:
        return self.special_ids(len(self))

    @property
    def fingerprint(self):
        return digest(
            {
                "words": [[(a.lane, a.kind) for a in w] for w in self.entries],
                "special": self.special,
            }
        )
