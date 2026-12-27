"""One-to-one time matching for arranger supervision and evaluation."""

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from itertools import pairwise
from math import isfinite

_EPS = 1e-12


def match_times(reference: Sequence[float], prediction: Sequence[float], tolerance: float):
    """Maximize matches, then minimize total absolute error in seconds.

    Ordered matches suffice because swapping crossing pairs never increases absolute
    error. A Fenwick tree stores the best prefix ending before a prediction index.
    Descending updates within a reference row prevent using the same onset twice.
    This takes O((n + edges) log m) work with edges only inside the scoring window.
    """
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid time tolerance")
    for seq in (reference, prediction):
        if any(not isfinite(x) for x in seq) or any(a > b for a, b in pairwise(seq)):
            raise ValueError("Expected finite timestamps in chronological order")
    if not len(reference) or not len(prediction):
        return []
    m = len(prediction)
    # count, negative accumulated error, backpointer. Earliest path wins exact ties.
    tree = [(0, 0.0, 0)] * (m + 1)
    links = []

    def query(column):
        best = (0, 0.0, 0)
        while column:
            best = max(best, tree[column])
            column -= column & -column
        return best

    for i, t in enumerate(reference):
        left = bisect_left(prediction, t - tolerance - _EPS)
        right = bisect_right(prediction, t + tolerance + _EPS)
        for j in range(right - 1, left - 1, -1):
            count, score, previous = query(j)
            links.append((i, j, previous))
            update = (count + 1, score - abs(t - prediction[j]), -len(links))
            col = j + 1
            while col <= m:
                tree[col] = max(tree[col], update)
                col += col & -col
    path = []
    _, _, cursor = query(m)
    while cursor:
        i, j, cursor = links[-cursor - 1]
        path.append((i, j))
    return path[::-1]
