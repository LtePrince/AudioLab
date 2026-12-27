"""Scoring over one-to-one matches of sorted timelines."""

from collections.abc import Sequence


def scores(hits: int, ref: int, pred: int) -> dict[str, float | None]:
    """An absent denominator has no support for this score."""
    return {
        "f1": 2 * hits / (ref + pred) if ref + pred else None,
        "precision": hits / pred if pred else None,
        "recall": hits / ref if ref else None,
    }


def record_matches(row: dict, name: str, ms: int, hits: int, ref: int, pred: int) -> None:
    """Keep counts alongside per-song scores for pooling across songs."""
    for key, value in scores(hits, ref, pred).items():
        row[f"{name}_{key}_{ms}"] = value
    row[f"{name}_matches_{ms}"] = hits
    row[f"{name}_reference"] = ref
    row[f"{name}_predicted"] = pred


def count_matches(reference: Sequence[float], prediction: Sequence[float], tolerance: float) -> int:
    """Fast maximum cardinality for null trials where timing tie-breaks cannot affect F1."""
    i = j = hits = 0
    while i < len(reference) and j < len(prediction):
        if prediction[j] < reference[i] - tolerance - 1e-12:
            j += 1
        elif prediction[j] > reference[i] + tolerance + 1e-12:
            i += 1
        else:
            hits += 1
            i += 1
            j += 1
    return hits
