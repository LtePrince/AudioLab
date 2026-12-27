"""Attack timing, local density and beat alignment. Pure releases are excluded."""

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from math import isfinite
from statistics import fmean

from audiolab.config.evaluation import EvaluationConfig
from audiolab.evaluation.diagnostics.time_shift import shifted_f1
from audiolab.types.charts import Chart, onset_times
from audiolab.types.evaluation import EvaluationSample, MetricResult, Row
from audiolab.utils.charts import match_times
from audiolab.utils.constants import TICKS_PER_BEAT
from audiolab.utils.evaluation import (
    count_matches,
    js_divergence,
    quantile,
    record_matches,
    segment_counts,
)

from ..completeness import onset_coverage

_DEFAULT = EvaluationConfig()
_IOI_MS = (62.5, 125, 250, 500, 1000)
_BEAT_TICKS = (0, 4, 8, 16, 24, TICKS_PER_BEAT)


def _ioi(times):
    # Round away sub-nanosecond subtraction errors at exact bin boundaries.
    intervals = [round(1000 * (b - a), 9) for a, b in pairwise(times)]
    return Counter(bisect_right(_IOI_MS, dt) for dt in intervals), quantile(intervals, 0.5)


def _alignment(times, bpm, beat_zero):
    if bpm is None or beat_zero is None or not times:
        return None
    phases = ((t - beat_zero) * bpm / 60 % 1 * TICKS_PER_BEAT for t in times)
    return fmean(max(0, 1 - min(abs(tick - p) for tick in _BEAT_TICKS)) for p in phases)


def _match(reference, prediction, config, duration):
    pairs = match_times(reference, prediction, config.tolerance_ms / 1000)
    if duration is not None:
        if not isfinite(duration) or duration <= 0:
            raise ValueError("Invalid recording duration")
        if any(
            len(times) and (times[0] < 0 or times[-1] > duration + 1e-12)
            for times in (reference, prediction)
        ):
            raise ValueError("Onset outside recording")
    return pairs


def _timing(reference, prediction, pairs, config, duration, track_id):
    row: Row = {}
    windows = (config.strict_ms, config.tolerance_ms, *config.extra_ms)
    for ms in windows:
        hits = (
            len(pairs)
            if ms == config.tolerance_ms
            else count_matches(reference, prediction, ms / 1000)
        )
        record_matches(row, "onset", ms, hits, len(reference), len(prediction))
    # Only the primary tolerance defines matched errors and coverage.
    errors = [(prediction[j] - reference[i]) * 1000 for i, j in pairs]
    dense = {
        index
        for k, (a, b) in enumerate(pairwise(reference))
        if b - a <= config.dense_ms / 1000
        for index in (k, k + 1)
    }
    matched = {i for i, _ in pairs}
    ref_ioi, ref_median = _ioi(reference)
    pred_ioi, pred_median = _ioi(prediction)
    row.update(
        onset_ratio=len(prediction) / len(reference) if len(reference) else None,
        reference_onsets=len(reference),
        predicted_onsets=len(prediction),
        matched_onsets=len(pairs),
        matched_mae_ms=fmean(map(abs, errors)) if errors else None,
        matched_bias_ms=fmean(errors) if errors else None,
        matched_p95_ms=quantile(map(abs, errors), 0.95),
        dense_onsets=len(dense),
        dense_missed=len(dense - matched),
        ioi_jsd=js_divergence(ref_ioi, pred_ioi),
        reference_ioi_median_ms=ref_median,
        ioi_median_ms=pred_median,
    )
    details = {
        "ioi_edges_ms": list(_IOI_MS),
        "reference_ioi": [ref_ioi[i] for i in range(len(_IOI_MS) + 1)],
        "predicted_ioi": [pred_ioi[i] for i in range(len(_IOI_MS) + 1)],
    }
    if duration is not None:
        first = [
            dt for (i, _), dt in zip(pairs, errors, strict=True) if reference[i] < duration / 3
        ]
        last = [
            dt for (i, _), dt in zip(pairs, errors, strict=True) if reference[i] >= duration * 2 / 3
        ]
        row["matched_drift_ms"] = fmean(last) - fmean(first) if first and last else None
        row["drift_observed"] = int(bool(first and last))
        segments = list(segment_counts(reference, prediction, duration, config.segment_seconds))
        row["density_mae"] = sum(abs(a - b) for _, _, a, b in segments) / duration
        row["density_hz"] = len(prediction) / duration
        row["reference_density_hz"] = len(reference) / duration
        details["segments"] = [
            {"start_s": lo, "end_s": hi, "reference": a, "predicted": b}
            for lo, hi, a, b in segments
        ]
        baseline = shifted_f1(
            reference,
            prediction,
            duration=duration,
            track_id=track_id,
            windows_ms=windows,
            trials=config.shift_trials,
        )
        for ms, shifted in baseline.items():
            f1 = row[f"onset_f1_{ms}"]
            row[f"onset_shift_f1_{ms}"] = shifted
            row[f"onset_gain_f1_{ms}"] = (
                f1 - shifted if f1 is not None and shifted is not None else None
            )
    return row, details


def evaluate_onsets(
    reference: Sequence[float],
    prediction: Sequence[float],
    *,
    config: EvaluationConfig = _DEFAULT,
    duration: float | None = None,
    track_id: str = "",
) -> Row:
    """Planner scoring accepts sorted attack timestamps without a chart or model."""
    pairs = _match(reference, prediction, config, duration)
    row = {}
    if "rhythm" in config.dimensions:
        row, _ = _timing(reference, prediction, pairs, config, duration, track_id)
    if "completeness" in config.dimensions:
        coverage, _ = onset_coverage(reference, prediction, {i for i, _ in pairs}, duration, config)
        row.update(coverage)
    return row


def _rests(chart: Chart):
    """An interval with an active hold is never a rest."""
    held, start = 0, 0.0
    for event in chart.events:
        if held == 0:
            yield start, event.time
        start = event.time
        for action in event.actions:
            if action.kind == "hold_begin":
                held += 1
            elif action.kind == "hold_end":
                held -= 1
    yield start, chart.duration


def compute(sample: EvaluationSample, config: EvaluationConfig) -> MetricResult:
    ref, pred = onset_times(sample.reference), onset_times(sample.prediction)
    duration = sample.reference.duration
    pairs = _match(ref, pred, config, duration)
    row, details = _timing(ref, pred, pairs, config, duration, sample.track_id)
    hit = {j for _, j in pairs}
    row["rest_insertions"] = sum(
        j not in hit
        for lo, hi in _rests(sample.reference)
        if hi - lo >= config.rest_ms / 1000
        for j in range(bisect_left(pred, lo), bisect_right(pred, hi))
    )
    row["beat_alignment"] = _alignment(pred, sample.bpm, sample.beat_zero)
    row["reference_beat_alignment"] = _alignment(ref, sample.bpm, sample.beat_zero)
    return MetricResult(values=row, details=details)
