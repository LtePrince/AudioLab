"""The same ordered event vocabulary is stored in snapshots and standalone artifacts."""

from pathlib import Path

from audiolab.types.charts import Action
from audiolab.types.datasets import Corpus, EventVocabulary
from audiolab.utils.files import artifact_path, digest, read_object, write_json

_FORMAT = "audiolab.vocabulary/2"


def vocabulary_to_dict(vocab: EventVocabulary) -> dict:
    return {
        "format": _FORMAT,
        "fingerprint": vocab.fingerprint,
        "entries": [[{"lane": a.lane, "kind": a.kind} for a in word] for word in vocab.entries],
        "counts": list(vocab.counts),
        "song_counts": list(vocab.song_counts),
        "theory_codes": list(vocab.theory_codes),
        "special": vocab.special,
    }


def vocabulary_from_dict(data: dict) -> EventVocabulary:
    try:
        if data["format"] != _FORMAT:
            raise ValueError("unsupported vocabulary format")
        vocab = EventVocabulary(
            tuple(tuple(Action(**a) for a in w) for w in data["entries"]),
            tuple(data["counts"]),
            tuple(data["song_counts"]),
            tuple(data["theory_codes"]),
        )
        special = data["special"]
        if (
            vocab.fingerprint != data["fingerprint"]
            or special != vocab.special
            or any(type(token) is not int for token in special.values())
        ):
            raise ValueError("vocabulary fingerprint or special IDs changed")
        return vocab
    except (TypeError, KeyError) as exc:
        raise ValueError("malformed vocabulary") from exc


def load_vocabulary(path: Path, corpus: Corpus | None = None) -> EventVocabulary:
    raw = read_object(artifact_path(path, "vocabulary.json"))
    if raw.pop("artifact_hash", None) != digest(raw):
        raise ValueError("vocabulary file integrity failure")
    if corpus is not None and (
        raw.get("training_fingerprint") != corpus.training_fingerprint
        or raw.get("projection_fingerprint") != corpus.projection_fingerprint
    ):
        raise ValueError("vocabulary training data or projection mismatch")
    return vocabulary_from_dict(raw)


def write_vocabulary(
    root: Path,
    vocab: EventVocabulary,
    corpus: Corpus,
    *,
    selection: dict,
    coverage: dict,
) -> None:
    """Store the training identity and coverage alongside the frozen mapping."""
    payload = dict(
        **vocabulary_to_dict(vocab),
        selection=selection,
        coverage=coverage,
        dataset_fingerprint=corpus.fingerprint,
        training_fingerprint=corpus.training_fingerprint,
        projection_fingerprint=corpus.projection_fingerprint,
    )
    payload["artifact_hash"] = digest(payload)
    write_json(root / "vocabulary.json", payload, exclusive=True)
    load_vocabulary(root, corpus)
