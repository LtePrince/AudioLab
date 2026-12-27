"""Public protocols, checkpoint sweeps, and failure isolation."""

from dataclasses import replace

import pytest

from audiolab.cli.main import main
from audiolab.config import Recipe
from audiolab.config.evaluation import DIMENSIONS, EvaluationConfig
from audiolab.evaluation import METRICS
from audiolab.runtime.benchmark import benchmark, sweep
from audiolab.runtime.experiments import train
from audiolab.runtime.registry import Registry
from audiolab.utils.datasets import open_index
from audiolab.utils.files import read_object, write_json


def test_profiles(tmp_path):
    assert tuple(METRICS) == DIMENSIONS
    assert EvaluationConfig.preset("standard") == EvaluationConfig()
    assert EvaluationConfig.preset("diagnostic").audio_limit == 3
    assert EvaluationConfig.preset("full").audio_limit is None
    path = tmp_path / "bad.toml"
    path.write_text("[evaluation]\nmissing = true")
    with pytest.raises(ValueError):
        EvaluationConfig.load(path)
    for kwargs in (
        dict(seeds=(1, 1)),
        dict(seeds=(False,)),
        dict(conditions=("silence",)),
        dict(dimensions=("audio",)),
        dict(dimensions=("rhythm",), conditions=("matched", "masked")),
        dict(window_stride=99),
        dict(mask_fraction=1),
        dict(extra_ms=(50,)),
        dict(shift_trials=-1),
        dict(audio_limit=0),
        dict(teacher_forcing=1),
    ):
        with pytest.raises(ValueError):
            EvaluationConfig(**kwargs)


def test_sweep_and_failed_cache_retries(tiny_library, tmp_path):
    ds, _ = tiny_library
    reg = Registry(tmp_path / "var")
    recipe = Recipe.load("configs/smoke.toml")
    result = train(reg, ds, "sweep", replace(recipe, train=replace(recipe.train, epochs=2)))
    ids = [row["model_id"] for row in result["history"]]
    out = tmp_path / "reports"
    summary = sweep(reg, ds, ids, output=out)
    assert summary["completed"], summary["errors"]
    assert summary["comparisons"]["val"]["models"] == ids
    assert set(summary["rankings"]["onset_f1_50"]) == set(ids)
    assert (out / "summary.csv").read_text(encoding="utf-8-sig").startswith("id,epoch")
    assert read_object(out / "summary.json")["completed"]
    args = [
        "--home",
        str(reg.home),
        "sweep",
        "--models",
        *ids,
        "--output",
        str(out),
        "--corpus",
        str(ds),
        "--cached-only",
        "--profile",
        "standard",
    ]
    assert main(args) == 0
    original = reg.get(ids[0])["evaluation"]
    path = next((reg.folder("sweep") / "evaluation" / "predictions").glob("*/*.json"))
    write_json(path, {**read_object(path), "checksum": "invalid"})
    assert main(args) == 2
    partial = read_object(out / "summary.json")
    assert not partial["completed"] and "rankings" not in partial
    assert "Changed cached" in next(iter(partial["errors"].values()))
    assert reg.get(ids[0])["evaluation"] == original
    with pytest.raises(ValueError):
        sweep(reg, ds, [ids[0]] * 2, output=out)
    with pytest.raises(ValueError, match="unique tracks"):
        benchmark(reg, ds, ids[0], selection=["missing"])
    with pytest.raises(ValueError, match="unique tracks"):
        track = open_index(ds).subset("val")[0]
        benchmark(reg, ds, ids[0], selection=[track.id, track.id])
    missing = benchmark(reg, ds, ids[0], config=EvaluationConfig(seeds=(999,)), cached_only=True)
    assert missing["errors"] and not missing["complete"] and not missing["macro"]
