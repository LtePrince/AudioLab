"""End-to-end paired diagnostics on a temporary CPU checkpoint and synthetic corpus."""

import csv
from dataclasses import replace
from unittest.mock import patch

import pytest

from audiolab.config import Recipe
from audiolab.config.evaluation import CONDITIONS, EvaluationConfig
from audiolab.inference import e2e_ar
from audiolab.runtime import checkpoints
from audiolab.runtime.benchmark import benchmark, runner
from audiolab.runtime.experiments import train
from audiolab.runtime.registry import Registry
from audiolab.utils.datasets import open_index


def test_paired_ar_diagnostics_and_cached_rescoring(tiny_library, tmp_path):
    ds, vocab = tiny_library
    reg = Registry(tmp_path / "runtime")
    run = train(reg, ds, "diagnostics", Recipe.load("configs/smoke-ar.toml"), vocabulary=vocab)
    mid = run["history"][-1]["model_id"]
    # Only the synthetic train split contains multiple independent recordings.
    track = next(t.id for t in open_index(ds).subset("train") if t.timestamp_count)
    cfg = EvaluationConfig.preset("diagnostic")
    options = dict(split="train", selection=(track,))
    with patch.object(runner, "evaluate_teacher", wraps=runner.evaluate_teacher) as teacher:
        report = benchmark(reg, ds, mid, config=cfg, **options)
        assert report["complete"], report["errors"]
        assert teacher.call_count == len(CONDITIONS)
    assert report["mismatched_tracks"][track] != track
    assert "target_difficulties" not in report
    with pytest.raises(ValueError, match="difficulty"):
        benchmark(reg, ds, mid, difficulty=14.0, **options)
    assert set(report["teacher_tracks"]) == set(CONDITIONS)
    assert len(cfg.seeds) > 1 and set(report["seed_results"]) == set(map(str, cfg.seeds))
    for result in report["seed_results"].values():
        traces = result["details"][track]["traces"]
        assert set(traces) == set(CONDITIONS)
        assert all(t["termination_reason"] in {"eos", "duration"} for t in traces.values())
        assert result["tracks"][track]["silence_event_nll_gain"] is not None
        assert result["tracks"][track]["mean_f1_gain"] is not None

    with patch.object(runner, "Predictor", side_effect=AssertionError("Unexpected model load")):
        cached = benchmark(
            reg, ds, mid, config=replace(cfg, strict_ms=20), cached_only=True, **options
        )
    assert cached["complete"], cached["errors"]
    assert cached["protocol_id"] != report["protocol_id"] and "onset_f1_20" in cached["macro"]
    assert cached["teacher_tracks"] == report["teacher_tracks"]
    for seed, result in report["seed_results"].items():
        assert (
            cached["seed_results"][seed]["details"][track]["traces"]
            == result["details"][track]["traces"]
        )

    # Broaden only the teacher cohort and check that the paired baseline stays matched.
    panel = benchmark(reg, ds, mid, config=cfg, teacher_full_split=True, **options)
    assert panel["complete"], panel["errors"]
    assert panel["teacher_forcing"]["paired_matched"] == report["teacher_forcing"]["matched"]
    assert panel["teacher_forcing"]["matched"]["examples"] == len(open_index(ds).subset("train"))
    assert panel["protocol_id"] != report["protocol_id"]


def test_adaln_targets_match_across_controls_and_isolate_overrides(rated_library, tmp_path):
    ds, vocab = rated_library
    reg = Registry(tmp_path / "runtime")
    cfg = Recipe.load("configs/smoke-ar.toml")
    model = replace(cfg.model, difficulty_embedding="mlp", difficulty_fusion="adaln")
    run = train(reg, ds, "rated", replace(cfg, model=model), vocabulary=vocab)
    mid = run["history"][-1]["model_id"]
    weights = checkpoints.read_snapshot(reg, mid)["weights"]
    assert weights["decoder.difficulty.mean"].item() == 14
    assert weights["decoder.difficulty.std"].item() == pytest.approx((8 / 3) ** 0.5)
    with (
        patch.object(e2e_ar, "generate", wraps=e2e_ar.generate) as decode,
        patch.object(runner, "evaluate_teacher", wraps=runner.evaluate_teacher) as teacher,
    ):
        paired = benchmark(
            reg,
            ds,
            mid,
            split="train",
            selection=["three"],
            config=EvaluationConfig(conditions=CONDITIONS),
        )
    assert paired["complete"], paired["errors"]
    assert paired["target_difficulties"] == {"three": 12.0}
    assert paired["mismatched_tracks"]["three"] in {"silence", "chord"}
    assert [c.kwargs["difficulty"] for c in decode.call_args_list] == [12.0] * len(CONDITIONS)
    assert [c.args[1].difficulty for c in teacher.call_args_list] == [12.0] * len(CONDITIONS)

    reference = benchmark(reg, ds, mid)
    assert reference["complete"], reference["errors"]
    assert reference["target_difficulties"] == reference["difficulties"] == {"spaced": 11.6}
    for difficulty in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="difficulty"):
            benchmark(reg, ds, mid, difficulty=difficulty)
    with (
        patch.object(e2e_ar, "generate", wraps=e2e_ar.generate) as decode,
        patch.object(runner, "evaluate_teacher", wraps=runner.evaluate_teacher) as teacher,
    ):
        override = benchmark(reg, ds, mid, difficulty=14)
    assert override["complete"], override["errors"]
    assert override["protocol_id"] != reference["protocol_id"]
    assert override["difficulties"] == reference["difficulties"]
    assert override["target_difficulties"] == {"spaced": 14.0}
    assert decode.call_args.kwargs["difficulty"] == teacher.call_args.args[1].difficulty == 14
    assert [r["protocol_id"] for r in reg.get(mid)["evaluations"]] == [reference["protocol_id"]]
    folder = reg.folder("rated") / "evaluation" / "difficulty-overrides"
    with next(folder.glob("*-val-*.csv")).open(encoding="utf-8-sig") as stream:
        row = next(row for row in csv.DictReader(stream) if row["track"] == "spaced")
        assert row["difficulty"] == "11.6" and row["target_difficulty"] == "14.0"
    with patch.object(runner, "Predictor", side_effect=AssertionError("Unexpected model load")):
        cached = benchmark(reg, ds, mid, difficulty=14.0, cached_only=True)
        assert cached["complete"] and cached["protocol_id"] == override["protocol_id"]
        missing = benchmark(reg, ds, mid, difficulty=0.0, cached_only=True)
        assert not missing["complete"]

    corpus = open_index(ds)
    unlabelled = tuple(replace(t, difficulty=None) for t in corpus.tracks)
    with patch.object(runner, "open_index", return_value=replace(corpus, tracks=unlabelled)):
        with pytest.raises(ValueError, match="spaced.*difficulty"):
            benchmark(reg, ds, mid)
