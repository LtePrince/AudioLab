"""Evaluation depends on canonical events, independent of both model families."""

from audiolab.utils.charts import match_times

from .metrics import (
    METRICS_VERSION,
    aggregate,
    compare_songs,
    evaluate,
    evaluate_onsets,
)

__all__ = [
    "METRICS_VERSION",
    "aggregate",
    "compare_songs",
    "evaluate",
    "evaluate_onsets",
    "match_times",
]
