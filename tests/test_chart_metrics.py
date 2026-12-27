"""Benchmark v2 chart scoring, independent of inference and stored experiments."""

import json
from dataclasses import asdict, replace
from random import Random
from statistics import fmean

import pytest

from audiolab.config.evaluation import EvaluationConfig
from audiolab.evaluation import Evaluator, evaluate_onsets, match_times
from audiolab.evaluation.metrics import arrangement, completeness, rhythm, stability
from audiolab.types.charts import Chart, Note, from_notes, onset_times
from audiolab.types.evaluation import EvaluationSample, GenerationTrace
from audiolab.utils.evaluation import count_matches, event_windows, quantile, segment_counts

CONFIG = EvaluationConfig(shift_trials=8, window_events=4, window_stride=3)


def taps(lanes, duration=10):
    return from_notes((Note(i, lane, "tap") for i, lane in enumerate(lanes, 1)), duration)


def test_planner_validation_and_dimension_filters():
    for values in ([1, 0], [float("nan")], [-1], [2.1]):
        with pytest.raises(ValueError):
            evaluate_onsets([], values, duration=2)
    for invalid in (0, -1, float("inf")):
        with pytest.raises(ValueError):
            evaluate_onsets([], [], duration=invalid)
    only_timing = replace(CONFIG, dimensions=("rhythm",))
    row = evaluate_onsets([1], [1.08], config=only_timing, duration=2)
    assert row["onset_f1_100"] == 1 and row["onset_f1_50"] == 0
    assert row["matched_mae_ms"] is None and row["onset_shift_f1_50"] is None
    assert "tail_10s_recall" not in row
    only_tail = replace(CONFIG, dimensions=("completeness",), tail_seconds=1.5)
    row = evaluate_onsets([1], [1.08], config=only_tail, duration=2)
    assert row["tail_1.5s_recall"] == 0
    assert "onset_f1_50" not in row


def test_shift_baseline_uses_paired_offsets_and_the_same_one_to_one_f1():
    chart = taps([0, 1, 2, 3, 1, 2, 0, 3, 0])
    times = onset_times(chart)
    rng = Random("eos-42/song")
    expected = []
    for _ in range(CONFIG.shift_trials):
        offset = rng.uniform(1, chart.duration - 1)
        shifted = sorted((t + offset) % chart.duration for t in times)
        expected.append(len(match_times(times, shifted, 0.05)) / len(times))
    result = rhythm.compute(EvaluationSample(chart, chart, track_id="song"), CONFIG)
    planner = evaluate_onsets(times, times, config=CONFIG, duration=chart.duration, track_id="song")
    assert result.values["onset_shift_f1_50"] == planner["onset_shift_f1_50"] == fmean(expected)
    assert planner["onset_gain_f1_50"] == 1 - fmean(expected)
    for _ in range(30):
        ref, pred = (sorted(rng.randrange(12) / 10 for _ in range(8)) for _ in range(2))
        assert count_matches(ref, pred, 0.1) == len(match_times(ref, pred, 0.1))


def test_rhythm_needs_a_beat_origin_and_excludes_releases():
    ref = from_notes([Note(0.25, 0, "hold", 1), Note(0.75, 2, "drag")], 3)
    pred = from_notes([Note(0.25, 0, "tap"), Note(0.25 + 4.5 / 32, 2, "tap")], 3)
    sample = EvaluationSample(ref, pred, bpm=60)
    assert rhythm.compute(sample, CONFIG).values["beat_alignment"] is None
    result = rhythm.compute(replace(sample, beat_zero=0.25), CONFIG)
    assert result.values["reference_beat_alignment"] == 1
    assert result.values["beat_alignment"] == 0.75
    assert result.values["ioi_jsd"] == 1
    assert sum(result.details["reference_ioi"]) == 1
    assert result.values["reference_ioi_median_ms"] == 500


def test_arrangement_counts_physical_notes_and_compares_patterns():
    ref = taps([0, 1, 2, 3])
    pred = taps([0, 1, 0, 1])
    result = arrangement.compute(EvaluationSample(ref, pred), CONFIG)
    assert result.values["type_jsd"] == result.values["chord_jsd"] == 0
    assert result.values["pattern_jsd"] == 1 and 0 < result.values["lane_jsd"] < 1
    assert result.details["reference"]["pattern"] == {"staircase": 1}
    assert result.details["prediction"]["pattern"] == {"alternate": 1}
    ref = from_notes([Note(1, 0, "hold", 2), Note(1, 1, "drag")], 4)
    pred = from_notes([Note(1, 0, "hold", 3), Note(1, 1, "drag")], 4)
    result = arrangement.compute(EvaluationSample(ref, pred), CONFIG)
    assert result.values["hold_ratio"] == result.values["drag_ratio"] == 0.5
    assert result.values["hold_duration_w1_s"] == 1
    assert result.values["hold_f1_50"] == 0
    assert result.values["chord_ratio"] == 1
    assert result.values["transition_jsd"] is None
    json.dumps(asdict(result), allow_nan=False)


def test_stability_counts_events_inside_runs_and_includes_the_final_window():
    ref = taps([0, 1] * 4)
    pred = taps([2] * 8)
    result = stability.compute(EvaluationSample(ref, pred), CONFIG)
    row = result.values
    assert row["longest_repeat"] == row["reference_longest_alternation"] == 8
    assert row["longest_alternation"] == 0
    assert row["repeat_ratio_8"] == 1 and row["repeat_ratio_16"] == 0
    assert row["dominant_word_ratio"] == 1 and row["reference_event_entropy_bits"] == 1
    assert row["ngram_repeat_ratio_2"] == pytest.approx(6 / 7)
    assert row["window_entropy_min_bits"] == 0
    assert list(event_windows(8, 4, 3)) == [(0, 4), (3, 7), (4, 8)]
    assert [w["start_s"] for w in result.details["windows"]] == [1, 4, 5]


def test_density_coverage_and_gap_support_use_the_recording_clock():
    ref = tuple(range(1, 12)) + (21,)
    pred = (1, 21)
    result = evaluate_onsets(ref, pred, duration=21, config=CONFIG)
    assert result["gaps_over10s_at_least10ref"] == 1
    assert result["segment_coverage"] == pytest.approx(2 / 3)
    assert result["density_mae"] == pytest.approx(10 / 21)
    assert list(segment_counts([0, 10, 20], [10], 20, 10)) == [(0, 10, 1, 0), (10, 20, 2, 1)]
    assert list(segment_counts([0.3], [0.9], 0.9, 0.3)) == [
        (0, 0.3, 0, 0),
        (0.3, 0.6, 1, 0),
        (0.6, 0.9, 0, 1),
    ]
    assert len(list(segment_counts([], [], 2.1, 0.3))) == 7
    assert quantile([0, 10], 0.95) == pytest.approx(9.5)


def test_hold_anomalies_use_strict_cutoffs_and_eos_requires_an_observed_stop():
    ref = from_notes([Note(39, 0, "tap")], 40)
    pred = from_notes([Note(10, 0, "hold", 40), Note(1, 1, "hold", 39.9995)], 40)
    sample = EvaluationSample(ref, pred)
    row = completeness.compute(sample, CONFIG).values
    assert row["holds_over_20s"] == 2
    assert row["holds_over_30s"] == row["holds_over_30s_at_end"] == 1
    assert row["terminated_eos"] is row["early_eos"] is row["forced_release_count"] is None
    trace = GenerationTrace("eos", 0, eos_time=0)
    sample = EvaluationSample(ref, Chart(40, ()), trace=trace)
    row = completeness.compute(sample, CONFIG).values
    assert row["terminated_eos"] == row["early_eos"] == 1
    stop = replace(
        sample, prediction=pred, trace=GenerationTrace("duration", 4, forced_release_count=1)
    )
    row = completeness.compute(stop, CONFIG).values
    assert row["terminated_duration"] == row["forced_release_count"] == 1
    assert row["early_eos"] == 0


def test_empty_charts_are_serializable_with_no_statistical_support():
    empty = Chart(10, ())
    result = Evaluator(CONFIG).compute(EvaluationSample(empty, empty))
    for name in (
        "onset_f1_50",
        "onset_shift_f1_50",
        "onset_gain_f1_50",
        "matched_drift_ms",
        "ioi_jsd",
        "beat_alignment",
        "chord_jsd",
        "hold_duration_w1_s",
        "segment_coverage",
        "window_entropy_min_bits",
        "ngram_repeat_ratio_4",
    ):
        assert result.values[name] is None
    json.dumps(asdict(result), allow_nan=False)
