"""Distribution statistics. Empty distributions have no statistical support."""

from collections.abc import Iterable, Mapping
from math import fsum, log2


def quantile(values: Iterable[float], p: float) -> float | None:
    """Linear interpolation between adjacent order statistics."""
    if not 0 <= p <= 1:
        raise ValueError("Quantile must be between 0 and 1")
    data = sorted(values)
    if not data:
        return None
    position = p * (len(data) - 1)
    i = int(position)
    return data[i] + (position - i) * (data[min(i + 1, len(data) - 1)] - data[i])


def entropy(counts: Mapping) -> float | None:
    """Shannon entropy in bits."""
    n = sum(counts.values())
    if not n:
        return None
    return fsum(c / n * log2(n / c) for c in counts.values() if c)


def js_divergence(left: Mapping, right: Mapping) -> float | None:
    """Jensen-Shannon divergence of two count histograms in bits, from 0 to 1."""
    n, m = sum(left.values()), sum(right.values())
    if not n or not m:
        return None

    def term(p, q):
        return p * log2(2 * p / (p + q)) if p else 0.0

    terms = []
    for key in left.keys() | right.keys():
        p, q = left.get(key, 0) / n, right.get(key, 0) / m
        terms.append((term(p, q) + term(q, p)) / 2)
    return max(0.0, min(fsum(terms), 1.0))
