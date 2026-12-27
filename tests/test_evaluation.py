"""Regression tests for matching, temporal semantics and aggregation."""

import itertools
import random
from pathlib import Path

import pytest

from audiolab.config.evaluation import EvaluationConfig
from audiolab.evaluation import aggregate, compare_songs, evaluate, evaluate_onsets, match_times
from audiolab.types.charts import Chart, Note, from_notes


def test_match_maximum_cardinality_then_minimum_error():
    assert match_times([0.1, 0.15], [0.14, 0.19], 0.05) == [(0, 0), (1, 1)]
    assert match_times([0.1, 0.2], [0.054, 0.105, 0.2], 0.05) == [(0, 1), (1, 2)]
    assert match_times([0, 0], [0], 0) == [(0, 0)]
    for values in [[1, 0], [float("nan")]]:
        with pytest.raises(ValueError):
            match_times(values, [0, 1], 0.05)
    with pytest.raises(ValueError):
        match_times([], [], float("inf"))


def test_sparse_matches_agree_with_exhaustive_search():
    rng = random.Random(46)
    for _ in range(100):
        a, b = [sorted(rng.randrange(12) for _ in range(5)) for _ in range(2)]

        def score(path, a=a, b=b):
            return (len(path), -sum(abs(a[i] - b[j]) for i, j in path))

        options = (
            list(zip(x, y, strict=True))
            for n in range(6)
            for x in itertools.combinations(range(5), n)
            for y in itertools.combinations(range(5), n)
        )
        optimum = max(score(p) for p in options if all(abs(a[i] - b[j]) <= 2 for i, j in p))
        assert score(match_times(a, b, 2)) == optimum


def test_complete_event_f1_requires_simultaneity():
    ref = from_notes((Note(0.1, 0, "tap"), Note(0.1, 1, "tap")), 1)
    pred = from_notes((Note(0.08, 0, "tap"), Note(0.12, 1, "tap")), 1)
    row = evaluate(ref, pred)
    assert row["joint_f1_50"] == row["action_f1_50"] == 1
    assert row["onset_f1_50"] == pytest.approx(2 / 3)
    assert row["event_f1_50"] == 0
    assert row["hold_end_f1_50"] is None
    assert row["matched_mae_ms"] == pytest.approx(20)
    assert row["matched_drift_ms"] is None
    assert abs(row["matched_bias_ms"]) == pytest.approx(20)


def test_hold_and_repeated_actions():
    ref = from_notes([Note(1, 0, "hold", 3), Note(1, 0, "drag"), Note(1, 0, "drag")], 6)
    pred = from_notes(
        [Note(1, 0, "hold", 3), Note(1, 0, "drag"), Note(2, 2, "tap"), Note(4, 3, "tap")], 6
    )
    score = evaluate(ref, pred)
    assert score["same_lane_f1_50"] == 0
    assert score["pure_release_f1_50"] == score["hold_end_f1_50"] == 1
    assert score["reference_onsets"] == 1
    assert score["overfull_reference_groups"] == 1
    assert score["rest_insertions"] == 1
    assert score["event_f1_50"] == pytest.approx(1 / 3)
    assert score["action_matches_50"] == 2
    assert evaluate(ref, ref)["event_f1_50"] == 1


def test_micro_and_macro_differ_and_empty_support_is_explicit():
    rows = {"miss": evaluate_onsets([0.2, 0.4, 0.6], []), "hit": evaluate_onsets([0.5], [0.51])}
    metrics = aggregate(rows)
    assert metrics["macro"]["onset_f1_50"] == 0.5
    assert metrics["micro"]["onset_f1_50"] == 0.4
    assert metrics["macro"]["matched_mae_ms"] == pytest.approx(10)
    assert rows["miss"]["matched_mae_ms"] is None
    assert metrics["support"]["matched_mae_ms"] == 1
    empty = compare_songs({"1": Chart(1, ())}, {"1": Chart(1, ())})
    assert empty["micro"]["onset_f1_50"] is None
    assert empty["support"]["matched_mae_ms"] == 0
    with pytest.raises(ValueError):
        compare_songs({"1": Chart(1, ())}, {})
    with pytest.raises(ValueError):
        aggregate(
            {
                "one": rows["hit"],
                "two": evaluate_onsets([0.2], [0.2], config=EvaluationConfig(10, 20)),
            }
        )


def test_config():
    assert (
        EvaluationConfig.load(Path(__file__).parents[1] / "configs/evaluation/standard.toml")
        == EvaluationConfig()
    )
    with pytest.raises(ValueError):
        EvaluationConfig(strict_ms=50, tolerance_ms=25)


def test_holds_must_match_both_ends_and_gaps_count_missed_onsets():
    ref = from_notes([Note(0.5, 0, "hold", 1.5)], 2)
    pred = from_notes([Note(0.5, 0, "hold", 1.8)], 2)
    score = evaluate(ref, pred)
    assert score["hold_start_f1_50"] == 1
    assert score["hold_f1_50"] == 0
    missed = evaluate_onsets(range(11), [], duration=11)
    assert missed["tail_10s_recall"] == 0
    assert missed["gaps_over10s_at_least10ref"] == 1
