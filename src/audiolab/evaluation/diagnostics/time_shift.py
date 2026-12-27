"""Chance onset F1 under circular shifts that preserve density and local rhythm."""

from collections.abc import Sequence
from random import Random
from statistics import fmean

from audiolab.utils.evaluation import count_matches


def shifted_f1(
    reference: Sequence[float],
    prediction: Sequence[float],
    *,
    duration: float,
    track_id: str,
    windows_ms: tuple[int, ...],
    trials: int,
) -> dict[int, float | None]:
    """Share offsets across checkpoints, scoring windows and decoding variants."""
    n = len(reference) + len(prediction)
    if not trials or duration <= 2 or not n:
        return dict.fromkeys(windows_ms)
    # Preserve the stream used by the original e400 paired-checkpoint experiment.
    rng = Random("eos-42/" + track_id)
    scores = {ms: [] for ms in windows_ms}
    for _ in range(trials):
        offset = rng.uniform(1, duration - 1)
        shifted = sorted((t + offset) % duration for t in prediction)
        for ms in scores:
            hits = count_matches(reference, shifted, ms / 1000)
            scores[ms].append(2 * hits / n)
    return {ms: fmean(values) for ms, values in scores.items()}
