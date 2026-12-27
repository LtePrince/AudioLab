"""Canonical 4K scoring, independent of model runtime and storage."""

from audiolab.utils.charts import match_times

from .aggregation import aggregate, compare_reports, select_models
from .evaluator import Evaluator, compare_songs, evaluate
from .metrics.rhythm import evaluate_onsets
from .registry import METRICS, METRICS_VERSION

__all__ = [
    "METRICS",
    "METRICS_VERSION",
    "Evaluator",
    "aggregate",
    "compare_reports",
    "compare_songs",
    "evaluate",
    "evaluate_onsets",
    "match_times",
    "select_models",
]
