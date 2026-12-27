"""Estimate audio dependence by changing the waveform while keeping labels fixed."""

from collections import defaultdict
from statistics import fmean

from audiolab.config.evaluation import EvaluationConfig
from audiolab.evaluation.diagnostics import mask_bounds, summarize_teacher
from audiolab.types.charts import Chart, onset_times
from audiolab.types.evaluation import EvaluationSample, MetricResult, Row
from audiolab.utils.evaluation import count_matches, scores


def _difference(a, b):
    return a - b if a is not None and b is not None else None


def _f1(reference, prediction, tolerance):
    hits = count_matches(reference, prediction, tolerance)
    return scores(hits, len(reference), len(prediction))["f1"]


def _event_f1(reference: Chart, prediction: Chart, tolerance: float):
    """An arrangement can change even if the onset clock is supplied externally."""

    def grouped(chart):
        times = defaultdict(list)
        for event in chart.events:
            times[event.actions].append(event.time)
        return times

    a, b = grouped(reference), grouped(prediction)
    hits = sum(count_matches(a[k], b[k], tolerance) for k in a.keys() & b.keys())
    return scores(hits, len(reference.events), len(prediction.events))["f1"]


def _generation(sample: EvaluationSample, config: EvaluationConfig, row: Row) -> None:
    tolerance = config.tolerance_ms / 1000
    duration = sample.reference.duration
    ref, pred = onset_times(sample.reference), onset_times(sample.prediction)
    row["matched_f1"] = _f1(ref, pred, tolerance)
    row["matched_event_f1"] = _event_f1(sample.reference, sample.prediction, tolerance)

    for name, chart in sample.controls.items():
        control = onset_times(chart)
        row[f"{name}_f1"] = _f1(ref, control, tolerance)
        row[f"{name}_event_f1"] = _event_f1(sample.reference, chart, tolerance)
        for metric in ("f1", "event_f1"):
            row[f"{name}_{metric}_gain"] = _difference(
                row[f"matched_{metric}"], row[f"{name}_{metric}"]
            )
        # Similarity of the outputs measures sensitivity without assuming a benefit.
        row[f"{name}_output_similarity"] = _f1(pred, control, tolerance)
        row[f"{name}_onsets_per_second"] = len(control) / duration
        if name == "masked":
            lo, hi = mask_bounds(duration, config.mask_fraction)
            local_ref, before, after = [
                [t for t in times if lo <= t < hi] for times in (ref, pred, control)
            ]
            row["masked_local_f1_gain"] = _difference(
                _f1(local_ref, before, tolerance), _f1(local_ref, after, tolerance)
            )
        if name == "shifted":
            # Undo only the known delay and exclude the truncated and padded edges.
            shift = config.audio_shift_seconds
            row["shifted_realigned_f1"] = _f1(
                [t for t in ref if 0 <= t + shift <= duration],
                [t - shift for t in control if 0 <= t - shift <= duration],
                tolerance,
            )

    for metric in ("f1", "event_f1"):
        gains = [row[f"{name}_{metric}_gain"] for name in sample.controls]
        observed = [x for x in gains if x is not None]
        row[f"mean_{metric}_gain"] = fmean(observed) if observed else None


def _teacher(sample: EvaluationSample, row: Row) -> None:
    summaries = {
        name: summarize_teacher({sample.track_id: raw}) for name, raw in sample.teacher.items()
    }
    matched = summaries["matched"]
    for name, summary in summaries.items():
        if name == "matched":
            continue
        # Positive gaps indicate an advantage for the matched waveform in both
        # diagnostics. NLL and accuracy have opposite preferred directions.
        for metric in ("time", "event", "eos"):
            row[f"{name}_{metric}_nll_gain"] = _difference(summary[metric], matched[metric])
        for metric in ("top1", "top5", "time25", "time50"):
            row[f"{name}_{metric}_gain"] = _difference(matched[metric], summary[metric])


def compute(sample: EvaluationSample, config: EvaluationConfig) -> MetricResult:
    """No paired observation means no estimate of dependence, even for high F1."""
    values: Row = {}
    if sample.controls:
        _generation(sample, config, values)
    if sample.teacher:
        _teacher(sample, values)
    return MetricResult(values)
