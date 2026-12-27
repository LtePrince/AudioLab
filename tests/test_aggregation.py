"""Benchmark reductions and reports on small, hand-computable observations."""

import csv
import json

import pytest

from audiolab.evaluation.aggregation import (
    aggregate,
    by_difficulty,
    combine_seeds,
    compare_reports,
    select_models,
)
from audiolab.evaluation.reporting import write_csv, write_report
from audiolab.utils.evaluation import record_matches


def _seed(tracks):
    return dict(
        tracks=tracks,
        errors={},
        expected=len(tracks),
        scored=len(tracks),
        complete=True,
        **aggregate(tracks),
    )


def _report(name, f1=0.7, repeat=3):
    row = dict(
        onset_f1_50=f1,
        onset_shift_f1_50=0.15,
        onset_gain_f1_50=f1 - 0.15,
        longest_repeat=repeat,
        onset_ratio=1.1,
        mean_f1_gain=None,
    )
    seeds = {"42": _seed({"测试曲": row})}
    return dict(
        id=name,
        dataset="test-corpus",
        split="val",
        full_split=True,
        mode="free",
        protocol_id="test-protocol",
        profile="standard",
        complete=True,
        errors={},
        expected=1,
        scored=1,
        seed_results=seeds,
        **combine_seeds(seeds),
    )


def test_macro_averages_within_tracks_first_micro_pools_original_generations():
    def row(matches, error, gain):
        data = dict(matched_onsets=matches, matched_mae_ms=error, mean_f1_gain=gain)
        record_matches(data, "action", 50, matches, 3, matches)
        return data

    seeds = {
        "1": _seed({"easy": row(3, 10, 1), "hard": row(0, None, 0)}),
        "2": _seed({"easy": row(1, 30, None), "hard": row(1, 20, 0)}),
    }
    summary = combine_seeds(seeds)
    assert summary["tracks"]["easy"]["action_f1_50"] == 0.75
    assert summary["macro"]["mean_f1_gain"] == 0.5
    assert summary["support"]["mean_f1_gain"] == 2
    assert summary["macro"]["matched_mae_ms"] == 20
    assert summary["micro"]["matched_mae_ms"] == 16
    assert summary["micro"]["joint_f1_50"] == pytest.approx(10 / 17)
    assert summary["stability"]["mean_f1_gain"]["std"] == 0.25
    assert summary["stability"]["mean_f1_gain"]["mean"] == 0.25
    assert summary["stability"]["matched_mae_ms"]["worst"] == {
        "seed": "2",
        "track": "easy",
        "value": 30,
    }
    assert summary["stability"]["action_f1_50"]["worst"]["track"] == "hard"
    groups = by_difficulty(summary["tracks"], {"easy": 8.4}, seed_results=seeds)
    assert groups["8"]["micro"]["matched_mae_ms"] == 15
    assert groups["unknown"]["macro"]["matched_mae_ms"] == 20


def test_single_seed_preserves_integer_counts_and_undefined_metrics():
    rows = {
        "a": {"longest_repeat": 3, "mean_f1_gain": None},
        "b": {"longest_repeat": 1, "mean_f1_gain": None},
        "c": {"longest_repeat": 8, "mean_f1_gain": None},
    }
    combined = combine_seeds({"42": _seed(rows)})
    assert isinstance(combined["tracks"]["a"]["longest_repeat"], int)
    assert combined["stability"]["mean_f1_gain"]["worst"] is None
    assert combined["stability"]["mean_f1_gain"]["std"] is None
    assert combined["stability"]["longest_repeat"]["std"] == 0
    groups = by_difficulty(rows, {"a": 12, "b": 12.9, "c": 13})
    assert groups["12"]["count"] == 2
    assert groups["12"]["macro"]["longest_repeat"] == 2
    assert groups["13"]["support"]["mean_f1_gain"] == 0


def test_partial_or_mixed_seed_reports_never_produce_totals():
    small, large = {}, {}
    record_matches(small, "onset", 25, 1, 1, 1)
    record_matches(large, "onset", 50, 1, 1, 1)
    good = _seed({"a": small})
    with pytest.raises(ValueError, match="Cannot mix scoring windows or tasks"):
        combine_seeds({"1": good, "2": _seed({"a": large})})
    with pytest.raises(ValueError, match="seed"):
        combine_seeds({})
    for partial in (
        _seed({"a": small, "b": small}),
        dict(good, errors={"b": "failed"}),
        dict(good, expected=2),
        dict(good, complete=False),
    ):
        result = combine_seeds({"1": good, "2": partial})
        assert set(result["tracks"]) == {"a"}
        assert (
            by_difficulty(result["tracks"], {"a": 12}, seed_results={"1": good, "2": partial}) == {}
        )
        assert not any(result[key] for key in ("macro", "micro", "support", "stability"))


def test_independent_rankings_exclude_undefined_scores_and_shift_baseline():
    a, b = _report("a"), _report("b", 0.8, 7)
    assert compare_reports(iter([a, b]))["metrics"]["onset_f1_50"] == {"a": 0.7, "b": 0.8}
    assert select_models([a, b]) == {
        "onset_f1_50": ["b", "a"],
        "onset_gain_f1_50": ["b", "a"],
        "longest_repeat": ["a", "b"],
    }
    assert select_models([]) == compare_reports([]) == {}


def test_selection_excludes_metrics_with_different_seed_support():
    reports = [_report("a"), _report("b")]
    for i, report in enumerate(reports):
        seeds = {
            str(j): _seed({"track": {"mean_f1_gain": 1 if i == j else None, "segment_coverage": 1}})
            for j in range(2)
        }
        report.update(seed_results=seeds, **combine_seeds(seeds))
    assert select_models(reports) == {"segment_coverage": ["a", "b"]}


def test_comparison_rejects_failures_duplicate_ids_and_mismatched_cohorts():
    a, b = _report("a"), _report("b")
    for change in (
        {"id": "a"},
        {"protocol_id": "other"},
        {"complete": False},
        {"scored": 0},
        {"errors": {"song": "failed"}},
        {"dataset": "other"},
        {"decode": {"temperature": 0.2}},
        {"tracks": {"other": {}}},
        {"seeds": [42, 43]},
        {"selection": ["wrong"]},
        {"mismatched_tracks": {"测试曲": "other"}},
        {"audio_selection": ["wrong"]},
        {"seed_results": {}},
        {"seed_results": {"43": b["seed_results"]["42"]}},
        {"seed_results": {"42": dict(b["seed_results"]["42"], complete=False)}},
    ):
        with pytest.raises(ValueError):
            compare_reports([a, b | change])


@pytest.mark.parametrize(
    "change", [{"full_split": False}, {"mode": "conditional"}, {"split": "test"}]
)
def test_selection_requires_full_free_validation(change):
    with pytest.raises(ValueError, match="full free-generation"):
        select_models([_report("a") | change])


def test_json_csv_tracks_summaries_diagnostics_and_errors(tmp_path):
    report = _report("a")
    report["difficulties"] = {"测试曲": 12.3}
    report["by_difficulty"] = by_difficulty(report["tracks"], report["difficulties"])
    report["teacher_forcing"] = {"silence": {"examples": 1, "step_loss": -1.5}}
    path = tmp_path / "nested" / "report.json"
    write_report(path, report)
    assert json.loads(path.read_text()) == report
    output = path.with_suffix(".csv")
    write_csv(output, report)
    with output.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all(row["id"] == "a" for row in rows)
    assert [r["seed"] for r in rows if r["scope"] == "track"] == ["", "42"]
    assert any(r["difficulty"] == "12" and r["scope"] == "macro" for r in rows)
    assert any(r["track"] == "测试曲" and r["onset_f1_50"] == "0.7" for r in rows)
    assert any(r["scope"] == "seed_std" and float(r["onset_f1_50"]) == 0 for r in rows)
    assert any(r["condition"] == "silence" and r["step_loss"] == "-1.5" for r in rows)
    failed = dict(report, complete=False, errors={"failed": "=message,with\nnewline"})
    write_csv(output, failed)
    with output.open(encoding="utf-8-sig", newline="") as stream:
        error = next(row for row in csv.DictReader(stream) if row["scope"] == "error")
    assert error["track"] == "failed" and error["error"] == "'=message,with\nnewline"


def test_diagnostic_subset_never_ranks_as_full_audio_evidence():
    reports = [_report("a"), _report("b")]
    for report in reports:
        seeds = {"42": _seed({"x": {"mean_f1_gain": 0.5}, "y": {"mean_f1_gain": None}})}
        report.update(
            expected=2, scored=2, audio_selection=["x"], seed_results=seeds, **combine_seeds(seeds)
        )
    assert "mean_f1_gain" not in select_models(reports)
