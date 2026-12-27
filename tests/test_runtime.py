"""Exercise the public runtime on an isolated library with real gradients and checkpoints."""

import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from audiolab.config import Recipe
from audiolab.config.evaluation import EvaluationConfig
from audiolab.runtime import benchmark, checkpoints
from audiolab.runtime.experiments import train
from audiolab.runtime.lineage import check_split
from audiolab.runtime.predict import Predictor
from audiolab.runtime.registry import Registry
from audiolab.training.engine import run_epoch
from audiolab.types.models import AudioBatch
from audiolab.types.training import LossOutput
from audiolab.utils.datasets import open_index


def _last(run):
    assert run["status"] == "completed"
    row = run["history"][-1]
    assert row["steps"] > 0 and row["validation"]["examples"] > 0
    return row["model_id"]


@pytest.mark.parametrize("ar", [False, True])
def test_resume_match_and_restore_standalone(tiny_library, tmp_path, ar):
    ds, vocab = tiny_library
    reg = Registry(tmp_path / "runtime")
    cfg = Recipe.load("configs/smoke-ar.toml" if ar else "configs/smoke.toml")
    cfg = replace(
        cfg,
        train=replace(cfg.train, epochs=2),
        model=replace(cfg.model, dropout=0.15),
        loader=replace(cfg.loader, speed_jitter=0.02),
    )
    kwargs = {"vocabulary": vocab} if ar else {}
    baseline = _last(train(reg, ds, "whole", cfg, **kwargs))

    def interrupt(row):
        assert row["epoch"] == 1
        raise InterruptedError("simulated stop")

    with pytest.raises(InterruptedError):
        train(reg, ds, "partial", cfg, progress=interrupt, **kwargs)
    status = reg.folder("partial") / "status.json"
    assert json.loads(status.read_bytes())["status"] == "interrupted"
    with pytest.raises(ValueError, match="Cannot resume"):
        train(
            reg,
            ds,
            "partial",
            replace(cfg, train=replace(cfg.train, lr=0.02)),
            resume=True,
            **kwargs,
        )
    resumed = _last(train(reg, ds, "partial", cfg, resume=True, **kwargs))
    a = checkpoints.read_snapshot(reg, baseline)["weights"]
    b = checkpoints.read_snapshot(reg, resumed)["weights"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    info = reg.get(resumed)
    path = tmp_path / "portable.pt"
    path.write_bytes(reg.path(resumed).read_bytes())
    with pytest.raises(ValueError, match="checksum"):
        Predictor.from_file(path, expected_hash="bad")
    audio = tmp_path / "rawchart/synthetic/spaced.wav"
    before = torch.get_rng_state()
    standalone = Predictor.from_file(path, expected_hash=info["sha256"])
    assert standalone(audio) == Predictor(reg, resumed)(audio)
    assert torch.equal(before, torch.get_rng_state())
    with pytest.raises(ValueError, match="Already completed"):
        train(reg, ds, "partial", cfg, resume=True, **kwargs)


def test_shared_encoder_and_frozen_planner(tiny_library, tmp_path):
    ds, vocab = tiny_library
    reg = Registry(tmp_path / "runtime")
    cfg = Recipe.load("configs/smoke.toml")
    planner = replace(cfg, loss=replace(cfg.loss, stage="planner"))
    pid = _last(train(reg, ds, "pretrain", planner))
    w = checkpoints.read_snapshot(reg, pid)["weights"]
    audio = tmp_path / "rawchart/synthetic/spaced.wav"
    planner_only = Predictor(reg, pid)
    planner_only.onsets(audio)
    with pytest.raises(ValueError, match="onsets"):
        planner_only(audio)
    with pytest.raises(ValueError, match="Data leakage"):
        check_split(reg, pid, open_index(ds).subset("train"))
    arranger = replace(cfg, loss=replace(cfg.loss, stage="arranger"))
    with pytest.raises(ValueError, match="init-from"):
        train(reg, ds, "no_parent", arranger)
    aid = _last(train(reg, ds, "arrange", arranger, init_from=pid))
    other = checkpoints.read_snapshot(reg, aid)["weights"]
    assert all(torch.equal(w[k], other[k]) for k in w if k.startswith(("encoder.", "planner.")))
    assert any(not torch.equal(w[k], other[k]) for k in w if k.startswith("arranger."))
    ar = Recipe.load("configs/smoke-ar.toml")
    ar = replace(ar, train=replace(ar.train, freeze_encoder=True))
    arid = _last(train(reg, ds, "events", ar, vocabulary=vocab, encoder_from=pid))
    ar_weights = checkpoints.read_snapshot(reg, arid)["weights"]
    assert all(torch.equal(w[k], ar_weights[k]) for k in w if k.startswith("encoder."))
    assert reg.get(arid)["parent"]["encoder_only"]
    with pytest.raises(ValueError, match="feature settings"):
        train(
            reg,
            ds,
            "wrong",
            replace(ar, audio=replace(ar.audio, hop=80)),
            vocabulary=vocab,
            encoder_from=pid,
        )
    with pytest.raises(ValueError, match="arranger"):
        benchmark.benchmark(reg, ds, arid, mode="conditional")


def test_reuse_prediction_with_new_metrics(tiny_library, tmp_path, monkeypatch):
    ds, _ = tiny_library
    reg = Registry(tmp_path / "runtime")
    cfg = Recipe.load("configs/smoke.toml")
    cfg = replace(cfg, train=replace(cfg.train, benchmark_every=1))
    run = train(reg, ds, "joint", cfg)
    mid = _last(run)
    assert run["history"][0]["free"]["errors"] == 0
    conditional = benchmark.benchmark(reg, ds, mid, mode="conditional")
    assert conditional["scored"] and not conditional["errors"]
    assert len(reg.get(mid)["evaluations"]) == 1
    monkeypatch.setattr(
        benchmark.runner, "Predictor", lambda *args: pytest.fail("should reuse predictions")
    )
    rescore = benchmark.benchmark(reg, ds, mid, config=EvaluationConfig(strict_ms=20))
    assert rescore["scored"] == conditional["scored"] and not rescore["errors"]
    assert len(reg.get(mid)["evaluations"]) == 2
    assert len(list((reg.folder("joint") / "evaluation" / "predictions").iterdir())) == 2
    with pytest.raises(FileExistsError):
        train(reg, ds, "joint", cfg)
    extended = replace(cfg, train=replace(cfg.train, epochs=2, benchmark_every=0))
    with pytest.raises(ValueError, match="Cannot resume"):
        train(reg, ds, "joint", extended, resume=True)


def test_budget_extension(tiny_library, tmp_path):
    ds, _ = tiny_library
    reg = Registry(tmp_path / "runtime")
    cfg = Recipe.load("configs/smoke.toml")
    mid = _last(train(reg, ds, "extend", cfg))
    cfg = replace(cfg, train=replace(cfg.train, epochs=2))
    run = train(reg, ds, "extend", cfg, resume=True)
    assert _last(run) != mid and run["history"][0]["model_id"] == mid


def test_epoch_denominators_are_per_label():
    class Loader(list):
        dataset = SimpleNamespace(set_epoch=lambda epoch: None)

    def objective(model, batch):
        n = batch.audio.mel.size(0)
        return LossOutput(
            torch.tensor(float(n)),
            {
                "weighted": (torch.tensor(float(n * n)), torch.tensor(n)),
                "empty": (torch.tensor(0.0), torch.tensor(0)),
            },
        )

    @dataclass
    class Batch:
        audio: AudioBatch

    loader = Loader(
        Batch(
            AudioBatch(
                torch.zeros(n, 1, 40),
                torch.zeros(n, 1),
                torch.ones(n, 1, dtype=torch.bool),
                torch.ones(n),
            )
        )
        for n in (1, 3)
    )
    result = run_epoch(torch.nn.Identity(), loader, objective, epoch=1, device="cpu")
    assert result["metrics"] == {"weighted": 2.5, "empty": None, "step_loss": 2.0}
    assert result["support"] == {"weighted": 4, "empty": 0}
