"""Recording coverage, unusually long holds and observed generation stops."""

from bisect import bisect_left, bisect_right
from itertools import pairwise

from audiolab.config.evaluation import EvaluationConfig
from audiolab.types.charts import Chart, onset_times, to_notes
from audiolab.types.evaluation import EvaluationSample, MetricResult
from audiolab.utils.charts import match_times
from audiolab.utils.evaluation import segment_counts


def onset_coverage(reference, prediction, matched, duration, config: EvaluationConfig):
    """Shared with onset-only planner evaluation. The tail is relative to the audio end."""
    values = {
        "unmatched_tail": sum(
            not len(prediction) or t > prediction[-1] + config.tolerance_ms / 1000
            for t in reference
        ),
        "first_onset_s": prediction[0] if len(prediction) else None,
        "last_onset_s": prediction[-1] if len(prediction) else None,
        "reference_first_onset_s": reference[0] if len(reference) else None,
        "reference_last_onset_s": reference[-1] if len(reference) else None,
    }
    if duration is None:
        return values, []
    start = bisect_left(reference, duration - config.tail_seconds)
    n = len(reference) - start
    missed = [t for i, t in enumerate(reference) if i not in matched]
    gaps = []
    for lo, hi in pairwise((0.0, *prediction, duration)):
        if hi - lo > config.gap_seconds:
            count = bisect_right(missed, hi) - bisect_left(missed, lo)
            if count >= 10:
                gaps.append({"start_s": lo, "end_s": hi, "missed_onsets": count})

    active = covered = 0
    for _, _, ref, pred in segment_counts(reference, prediction, duration, config.segment_seconds):
        if ref:
            active += 1
            covered += int(pred > 0)
    values.update(
        {
            f"tail_{config.tail_seconds:g}s_recall": sum(i >= start for i in matched) / n
            if n
            else None,
            f"gaps_over{config.gap_seconds:g}s_at_least10ref": len(gaps),
            "active_segments": active,
            "covered_segments": covered,
            "segment_coverage": covered / active if active else None,
        }
    )
    return values, gaps


def _holds(chart: Chart, thresholds: tuple[int, ...]):
    holds = [(n.end - n.time, n.end) for n in to_notes(chart) if n.kind == "hold"]
    result = {"longest_hold_s": max((d for d, _ in holds), default=0.0)}
    for seconds in thresholds:
        name = f"holds_over_{seconds:g}s"
        releases = [end for d, end in holds if d > seconds]
        result[name] = len(releases)
        result[name + "_at_end"] = sum(chart.duration - end < 0.001 for end in releases)
    return result


def compute(sample: EvaluationSample, config: EvaluationConfig) -> MetricResult:
    ref, pred = onset_times(sample.reference), onset_times(sample.prediction)
    tolerance = config.tolerance_ms / 1000
    matched = {i for i, _ in match_times(ref, pred, tolerance)}
    row, gaps = onset_coverage(ref, pred, matched, sample.reference.duration, config)
    for prefix, chart in (("reference_", sample.reference), ("", sample.prediction)):
        row.update(
            {prefix + key: val for key, val in _holds(chart, config.hold_duration_seconds).items()}
        )

    # A valid chart alone cannot distinguish an EOS from a duration cap.
    trace = sample.trace
    reason = trace.termination_reason if trace else None
    eos = trace.eos_time if trace else None
    row.update(
        terminated_eos=int(reason == "eos") if trace else None,
        terminated_duration=int(reason == "duration") if trace else None,
        eos_time_s=eos,
        early_eos=int(eos is not None and bool(ref) and ref[-1] > eos + tolerance)
        if trace
        else None,
        forced_release_count=trace.forced_release_count if trace else None,
    )
    return MetricResult(values=row, details={"gaps": gaps, "termination_reason": reason})
