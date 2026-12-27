"""Contiguous event windows and disjoint recording segments."""

from bisect import bisect_left
from collections.abc import Iterator, Sequence
from decimal import Decimal
from math import ceil


def event_windows(length: int, size: int, stride: int) -> Iterator[tuple[int, int]]:
    """Full half-open windows, anchoring one at the end if the stride skipped it."""
    if length >= size:
        for start in range(0, length - size + 1, stride):
            yield start, start + size
        if (length - size) % stride:
            yield length - size, length


def segment_counts(
    reference: Sequence[float], prediction: Sequence[float], duration: float, seconds: float
) -> Iterator[tuple[float, float, int, int]]:
    """Count onsets in [start, end), including duration itself in the final segment."""
    # Configured decimal boundaries must stay exact (e.g. 3 * 0.1 is 0.3).
    step = Decimal(str(seconds))
    count = ceil(Decimal(str(duration)) / step)
    start = 0.0
    i = j = 0
    for k in range(1, count + 1):
        end = float(k * step) if k < count else duration
        a = bisect_left(reference, end, i) if k < count else len(reference)
        b = bisect_left(prediction, end, j) if k < count else len(prediction)
        yield start, end, a - i, b - j
        start, i, j = end, a, b
