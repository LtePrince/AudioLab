"""Action collapse and local diversity, independent of model vocabulary IDs."""

from collections import Counter
from itertools import groupby
from statistics import fmean

from audiolab.config.evaluation import EvaluationConfig
from audiolab.types.charts import Chart
from audiolab.types.evaluation import EvaluationSample, MetricResult
from audiolab.utils.evaluation import entropy, event_windows


def _profile(chart: Chart, config: EvaluationConfig):
    # Each word is the full simultaneous multiset, including releases, ignoring time.
    words = [e.actions for e in chart.events]
    counts = Counter(words)
    runs = [sum(1 for _ in run) for _, run in groupby(words)]
    longest = alternating = 0
    for i in range(2, len(words)):
        alternating = (
            max(3, alternating + 1) if words[i] == words[i - 2] and words[i] != words[i - 1] else 0
        )
        longest = max(longest, alternating)
    values = {
        "unique_words": len(counts),
        "longest_repeat": max(runs, default=0),
        "longest_alternation": longest,
        "dominant_word_ratio": max(counts.values(), default=0) / max(1, len(words)),
        "event_entropy_bits": entropy(counts),
    }
    for threshold in config.repeat_lengths:
        repeated = sum(n for n in runs if n >= threshold)
        values[f"repeat_ratio_{threshold}"] = repeated / max(1, len(words))
        values[f"repeat_ge_{threshold}"] = int(values["longest_repeat"] >= threshold)
        values[f"alternation_ge_{threshold}"] = int(longest >= threshold)
    for n in config.ngram_sizes:
        total = len(words) - n + 1
        unique = len({tuple(words[i : i + n]) for i in range(total)})
        values[f"ngram_repeat_ratio_{n}"] = (total - unique) / total if total > 0 else None

    windows = []
    for start, end in event_windows(len(words), config.window_events, config.window_stride):
        local = Counter(words[start:end])
        windows.append(
            {
                "start_s": chart.events[start].time,
                "end_s": chart.events[end - 1].time,
                "entropy_bits": entropy(local),
                "dominant_word_ratio": max(local.values()) / (end - start),
            }
        )
    entropies = [window["entropy_bits"] for window in windows]
    values.update(
        window_entropy_min_bits=min(entropies, default=None),
        window_entropy_mean_bits=fmean(entropies) if entropies else None,
        window_dominant_word_max=max(
            (window["dominant_word_ratio"] for window in windows), default=None
        ),
    )
    return values, windows


def compute(sample: EvaluationSample, config: EvaluationConfig) -> MetricResult:
    ref, ref_windows = _profile(sample.reference, config)
    row, windows = _profile(sample.prediction, config)
    row.update({"reference_" + name: value for name, value in ref.items()})
    row["constrained_steps"] = sample.trace.constrained_steps if sample.trace else None
    return MetricResult(values=row, details={"reference_windows": ref_windows, "windows": windows})
