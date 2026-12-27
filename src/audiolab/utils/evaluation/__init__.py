"""Evaluation primitives independent of model code and benchmark configuration."""

from .matching import count_matches, record_matches, scores
from .statistics import entropy, js_divergence, quantile
from .window import event_windows, segment_counts

__all__ = [
    "count_matches",
    "entropy",
    "event_windows",
    "js_divergence",
    "quantile",
    "record_matches",
    "scores",
    "segment_counts",
]
