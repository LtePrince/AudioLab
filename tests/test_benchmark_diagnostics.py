"""End-to-end paired diagnostics on a temporary CPU checkpoint and synthetic corpus."""

from dataclasses import replace
from unittest.mock import patch

from audiolab.config import Recipe
from audiolab.config.evaluation import CONDITIONS, EvaluationConfig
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
