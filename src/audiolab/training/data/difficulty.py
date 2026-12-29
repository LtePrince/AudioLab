"""Read chart-level controls without loading audio or fitting on held-out charts."""

from statistics import fmean, pstdev

from audiolab.types.datasets import Track
from audiolab.utils.datasets import validate_difficulty


def chart_rating(track: Track) -> float:
    try:
        return validate_difficulty(track.difficulty, required=True)
    except ValueError as exc:
        raise ValueError(f"{track.id}: {exc}") from exc


def difficulty_stats(train: tuple[Track, ...]) -> tuple[float, float]:
    if not train or any(t.split != "train" for t in train):
        raise ValueError("Difficulty statistics require training tracks only")
    values = [chart_rating(t) for t in train]
    # A one-rating corpus has no variation. Its sole value maps to zero.
    return fmean(values), pstdev(values) or 1.0
