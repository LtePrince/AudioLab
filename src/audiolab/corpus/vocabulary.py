"""Deterministic selection over only the training recordings."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import combinations_with_replacement
from pathlib import Path

from audiolab.types.charts import Chart, Word
from audiolab.types.datasets import SPLITS, Corpus, EventVocabulary
from audiolab.utils.constants import ACTION_KINDS
from audiolab.utils.datasets import open_index, read_chart, write_vocabulary
from audiolab.utils.files import publish

from .config import VocabularySettings

# Six single-key states (including empty) and 15 unordered two-key states.
_PAIR_CODES = {pair: i for i, pair in enumerate(combinations_with_replacement(range(1, 6), 2), 6)}


def theory_code(word: Word) -> int:
    """Preserve all base-6 IDs. Rank extended states with the base-6 block skipped."""
    lanes = [[] for _ in range(4)]
    for a in word:
        lanes[a.lane].append(ACTION_KINDS.index(a.kind) + 1)
    digits = []
    for keys in lanes:
        if len(keys) > 2:
            raise ValueError("4K vocabulary supports at most two actions per lane")
        digits.append(_PAIR_CODES[tuple(sorted(keys))] if len(keys) == 2 else sum(keys))
    if max(digits) < 6:
        return sum(d * 6**i for i, d in enumerate(digits))
    rank = sum(d * 21**i for i, d in enumerate(digits))
    skipped = 0
    for i in reversed(range(4)):
        skipped += min(digits[i], 6) * 6**i
        if digits[i] >= 6:
            break
    return 6**4 + rank - skipped


def select_vocabulary(
    records: Iterable[tuple[str, str, Chart]], settings: VocabularySettings
) -> EventVocabulary:
    counts = Counter()
    songs = defaultdict(set)
    for recording, style, chart in records:
        if settings.style is not None and settings.style != style:
            continue
        for event in chart.events:
            counts[event.actions] += 1
            songs[event.actions].add(recording)
    selected = sorted(
        (
            word
            for word in counts
            if counts[word] >= settings.min_count and len(songs[word]) >= settings.min_songs
        ),
        key=lambda w: (-counts[w], -len(songs[w]), theory_code(w)),
    )[: settings.max_size]
    if not selected:
        raise ValueError("no training events pass the vocabulary settings")
    return EventVocabulary(
        tuple(selected),
        tuple(counts[w] for w in selected),
        tuple(len(songs[w]) for w in selected),
        tuple(theory_code(w) for w in selected),
    )


@dataclass(frozen=True, slots=True)
class VocabularyBuilder:
    settings: VocabularySettings = VocabularySettings()

    def _records(self, corpus: Corpus) -> Iterable[tuple[str, str, Chart]]:
        for track in corpus.subset("train"):
            if self.settings.style is not None and track.style != self.settings.style:
                continue
            chart = read_chart(track)
            # A projection can ignore releases when counting contacts. AR must encode
            # every release. The canonical action order keeps equal lanes adjacent.
            for event in chart.events:
                actions = event.actions
                for i in range(2, len(actions)):
                    if actions[i].lane == actions[i - 2].lane:
                        raise ValueError(
                            f"{track.id} at {event.time}s, lane {actions[i].lane}: "
                            "AR supports at most two actions per lane including releases. "
                            "Use count_releases = true when projecting this collection."
                        )
            yield track.recording, track.style, chart

    def build(self, corpus: Corpus) -> EventVocabulary:
        """Fit on training tracks exclusively, without reading the held-out charts."""
        return select_vocabulary(self._records(corpus), self.settings)


def measure_coverage(corpus: Corpus, vocab: EventVocabulary) -> dict:
    known = set(vocab.entries)
    coverage = {}
    for split in SPLITS:
        total = unknown = holds = 0
        for t in corpus.subset(split):
            for event in read_chart(t).events:
                total += 1
                if event.actions not in known:
                    unknown += 1
                    holds += any(a.kind.startswith("hold") for a in event.actions)
        coverage[split] = dict(
            total=total,
            unknown=unknown,
            unknown_with_hold=holds,
            coverage=(total - unknown) / total if total else None,
        )
    return coverage


def build_vocabulary(
    dataset: Path, output: Path, settings: VocabularySettings | None = None
) -> dict:
    corpus = open_index(dataset)
    builder = VocabularyBuilder(settings or VocabularySettings())
    vocab = builder.build(corpus)
    coverage = measure_coverage(corpus, vocab)
    with publish(output, sources=[dataset]) as root:
        write_vocabulary(root, vocab, corpus, selection=asdict(builder.settings), coverage=coverage)
    return dict(entries=len(vocab), fingerprint=vocab.fingerprint, coverage=coverage)
