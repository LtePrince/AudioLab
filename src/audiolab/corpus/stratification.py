"""Match the chart difficulty distribution across indivisible recording groups."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import inf
from typing import Protocol

from audiolab.types.datasets import SPLITS
from audiolab.utils.files import digest

from .config import SplitSettings


@dataclass(frozen=True, slots=True)
class SplitPool:
    """Per-chart difficulties, grouped by free recording or by already fixed split."""

    groups: dict[str, tuple[float | None, ...]]
    fixed: dict[str, tuple[float | None, ...]]


class SplitStrategy(Protocol):
    """Return one label for each free recording. Fixed recording IDs stay private."""

    algorithm: str

    def split(self, pool: SplitPool, settings: SplitSettings) -> dict[str, str]: ...


def _quotas(total: int, settings: SplitSettings) -> dict[str, int]:
    """Apportion integer chart counts by largest remainder, ties in SPLITS order."""
    percentages = {
        "train": 100 - settings.val_percent - settings.test_percent,
        "val": settings.val_percent,
        "test": settings.test_percent,
    }
    scaled = {name: total * percent for name, percent in percentages.items()}
    quotas = {name: value // 100 for name, value in scaled.items()}
    order = sorted(SPLITS, key=lambda name: scaled[name] % 100, reverse=True)
    for name in order[: total - sum(quotas.values())]:
        quotas[name] += 1
    return quotas


def _rank(difficulty: float | None) -> float:
    # Missing ratings form a separate stratum after all finite ratings.
    return inf if difficulty is None else difficulty


def _open_quantiles(ratings: list[float], fixed: list[float], quota: int) -> list[float]:
    """Reserve the nearest quantile slots for fixed charts before matching free ones."""
    if len(fixed) >= quota:
        return []
    # A split with q charts should sample the corpus at (i + 0.5) / q.
    # Equal ratings occupy a range of ranks. Center their slots on its midpoint.
    slots = [(i + 0.5) / quota for i in range(quota)]
    available = []
    cursor = 0
    remaining = len(fixed)
    for value, count in sorted(Counter(fixed).items()):
        low = bisect_left(ratings, value)
        high = bisect_right(ratings, value)
        center = (low + high) * quota / (2 * len(ratings))
        # Leave enough slots for higher fixed ratings, even at the top of the range.
        start = min(max(cursor, round(center - count / 2)), quota - remaining)
        available.extend(slots[cursor:start])
        cursor = start + count
        remaining -= count
    available.extend(slots[cursor:])
    return available


def _assign_batch(
    groups: dict[str, tuple[float, ...]],
    fixed: dict[str, list[float]],
    quotas: dict[str, int],
    ratings: list[float],
    seed: int,
) -> dict[str, str]:
    """Walk the actual chart ratings in a batch of equal-sized recordings."""
    reserved = {name: len(values) for name, values in fixed.items()}
    active = [name for name in SPLITS if quotas[name]]
    slots = {name: _open_quantiles(ratings, fixed[name], quotas[name]) for name in active}

    # Count each chart at its own rating, even if its recording spans several levels.
    ranked = []
    for key, values in groups.items():
        tie = digest([seed, key])
        for rating, count in Counter(values).items():
            ranked.append((rating, tie, key, count))

    seen = Counter()
    labels = {}
    for _, _, key, count in sorted(ranked):
        if key not in labels:
            size = len(groups[key])
            # Prefer splits that can fit the whole recording. Among them, take
            # the earliest open quantile (midpoint of the block for equal ratings).
            priorities = {}
            for name in active:
                overflow = max(0, reserved[name] + size - quotas[name])
                first = seen[name]
                last = first + count - 1
                positions = slots[name]
                midpoint = (
                    (positions[first] + positions[last]) / 2 if last < len(positions) else inf
                )
                priorities[name] = (overflow, midpoint)

            label = min(active, key=priorities.__getitem__)
            labels[key] = label
            reserved[label] += size
        seen[labels[key]] += count
    return labels


class DifficultyStratifiedSplit:
    algorithm = "difficulty-quantile-recording/1"

    def split(self, pool: SplitPool, settings: SplitSettings) -> dict[str, str]:
        fixed = {name: list(map(_rank, values)) for name, values in pool.fixed.items()}
        ratings = [value for values in fixed.values() for value in values]

        # Place large indivisible groups first. Singletons can fill small gaps.
        batches = defaultdict(dict)
        for key, values in pool.groups.items():
            group = tuple(map(_rank, values))
            batches[len(group)][key] = group
            ratings.extend(group)

        ratings.sort()
        quotas = _quotas(len(ratings), settings)
        labels = {}
        for size in sorted(batches, reverse=True):
            batch = batches[size]
            assigned = _assign_batch(batch, fixed, quotas, ratings, settings.seed)
            for key, name in assigned.items():
                fixed[name].extend(batch[key])
            labels.update(assigned)
        return labels
