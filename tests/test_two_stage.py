"""Shape, clock, gradient and generation contracts for the two-stage task."""

from dataclasses import replace

import pytest
import torch

from audiolab.config import DecodeConfig, LossConfig, TwoStageConfig
from audiolab.inference.two_stage import detect, generate, predict_onsets
from audiolab.model.encoder import interpolate
from audiolab.model.two_stage import TwoStage
from audiolab.training.two_stage import configure, loss, planner_terms
from audiolab.types.charts import onset_times
from audiolab.types.models import AudioBatch, Plan
from audiolab.types.training import (
    ActionTargets,
    ArrangerBatch,
    JointBatch,
    OnsetTargets,
    PlannerBatch,
)


@pytest.fixture
def config():
    torch.manual_seed(23)
    return TwoStageConfig(
        n_mels=4,
        dim=12,
        heads=3,
        encoder_layers=1,
        decoder_layers=2,
        dropout=0.0,
        context=3,
        grid_seconds=0.01,
    )


def audio(frames=12):
    return AudioBatch(
        torch.randn(1, frames, 4),
        torch.arange(frames, dtype=torch.double)[None] * 0.02,
        torch.ones((1, frames), dtype=torch.bool),
        torch.tensor([frames * 0.02], dtype=torch.double),
    )


@pytest.mark.parametrize("kind", ["cnn", "lfr"])
@pytest.mark.parametrize("frames", [1, 8, 9])
def test_padding_and_real_clock(kind, frames, config):
    model = TwoStage(replace(config, encoder=kind)).eval()
    tiny = audio(frames)
    longer = audio(frames + 7)
    padded = AudioBatch(
        torch.cat((tiny.mel, torch.randn(1, 7, 4) * 500), 1),
        longer.times,
        torch.arange(frames + 7)[None] < frames,
        tiny.durations,
    )
    reference = model.encode(tiny)
    mixed = model.encode(padded)
    n = (frames + 1) // 2
    assert reference.hidden.shape == (1, n, config.dim)
    assert int(mixed.valid.sum()) == n
    assert not mixed.hidden[:, n:].count_nonzero()
    torch.testing.assert_close(reference.seconds, tiny.times[:, ::2])
    torch.testing.assert_close(reference.hidden, mixed.hidden[:, :n], atol=1e-5, rtol=1e-5)
    aligned, _ = interpolate(mixed, tiny.durations[:, None])
    torch.testing.assert_close(aligned, mixed.hidden[:, n - 1 : n])


def test_lfr_stack_order(config):
    front = TwoStage(replace(config, stack=3)).encoder.frontend
    with torch.no_grad():
        front.project.weight.copy_(torch.eye(12))
        front.project.bias.zero_()
    signal = audio(5)
    frames = front(signal).hidden.view(1, 3, 3, 4)
    torch.testing.assert_close(frames[:, 1], signal.mel[:, 1:4])
    assert not frames[:, 0, 0].count_nonzero()
    assert not frames[:, -1, -1].count_nonzero()


@pytest.mark.parametrize(
    ("stage", "encoder", "planner", "arranger"),
    [("planner", True, True, False), ("arranger", False, False, True), ("joint", True, True, True)],
)
def test_loss_and_freezing(stage, encoder, planner, arranger, config):
    model = TwoStage(config)
    cfg = LossConfig(stage=stage)
    configure(model, cfg)
    times = torch.tensor([[0.01, 0.02, 0.10, 0.18]], dtype=torch.double)
    valid = torch.ones_like(times, dtype=torch.bool)
    onsets = OnsetTargets(times, valid)
    counts = torch.zeros((1, 4, 4, 4))
    counts[0, 0, 1, 0] = 2
    counts[0, 1, 2, 3] = 1
    counts[0, 2, 0, 2] = 1
    lengths = torch.zeros(1, 4, 4)
    lengths[0, 1, 2] = 0.03
    actions = ActionTargets(
        times, valid, counts, lengths, torch.tensor([[True, True, True, False]])
    )
    batch = {
        "planner": PlannerBatch(audio(), onsets),
        "arranger": ArrangerBatch(audio(), actions),
        "joint": JointBatch(audio(), onsets, actions),
    }[stage]
    result = loss(model, batch, cfg)
    assert torch.isfinite(result.loss)
    if planner:
        assert int(result.stats["offset"][1]) == 4
    if arranger:
        assert int(result.stats["action"][1]) == 3
        assert int(result.stats["repeat"][1]) == 2
        assert int(result.stats["hold"][1]) == 1
    result.loss.backward()
    for network, expected in (
        (model.encoder, encoder),
        (model.planner, planner),
        (model.arranger, arranger),
    ):
        gradients = [p.grad for p in network.parameters() if p.grad is not None]
        assert bool(gradients) == expected
        assert all(g.isfinite().all() for g in gradients)


def test_reject_cell_collisions_and_check_grid_budget(config):
    model = TwoStage(config)
    _, plan = model(audio())
    with pytest.raises(ValueError, match="one cell"):
        planner_terms(
            plan,
            OnsetTargets(torch.tensor([[0.001, 0.002]]), torch.ones(1, 2, dtype=torch.bool)),
            0.01,
        )
    with pytest.raises(ValueError, match="grid"):
        model(replace(audio(), durations=torch.tensor([12000.0], dtype=torch.double)))


def test_score_order_nms_masks_and_exact_boundary():
    plan = Plan(
        torch.tensor([[2.0, 6.0, 5.0, 1.0, 4.0, 9.0]]),
        torch.zeros(1, 6),
        torch.tensor([[True, True, True, True, True, False]]),
    )
    assert detect(plan, 0.01, 0.05, DecodeConfig(min_gap=0.03)) == pytest.approx((0.01, 0.04))
    with pytest.raises(RuntimeError, match="max_events"):
        detect(plan, 0.01, 0.05, DecodeConfig(max_events=1, min_gap=0.01))


def test_incremental_and_parallel_arrangement(config):
    model = TwoStage(config).eval()
    cues = torch.randn(1, 7, config.dim)
    previous = torch.randn(1, 7, 20)
    parallel = model.arranger.teacher(cues, previous)
    steps = []
    cache = None
    for i in range(7):
        if i % config.context == 0:
            cache = None
        out, cache = model.arranger(cues[:, i : i + 1], previous[:, i : i + 1], cache)
        steps.append(out.present)
    torch.testing.assert_close(torch.cat(steps, 1), parallel.present)


def test_supplied_clock_disallows_overlapping_holds_and_counts_duplicates(config):
    model = TwoStage(config).eval()
    with torch.no_grad():
        model.arranger.readout.weight.zero_()
        bias = model.arranger.readout.bias
        bias.fill_(-8.0)
        bias[0] = bias[3] = 8.0
        bias[16] = 0.0
        bias[28:] = 0.0
    clock = (0.01, 0.03, 0.13, 0.2)
    song = generate(model, audio(), DecodeConfig(), onsets=clock)
    assert onset_times(song) == clock
    assert sum(a.kind == "hold_begin" for e in song.events for a in e.actions) == 1
    assert sum(a.kind == "tap" for e in song.events for a in e.actions) == 8
    assert generate(model, audio(), DecodeConfig(), onsets=()).events == ()
    with pytest.raises(ValueError, match="increasing"):
        generate(model, audio(), DecodeConfig(), onsets=(0.2, 0.18))


def test_free_planner_uses_audio_only(config):
    model = TwoStage(config).eval()
    with torch.no_grad():
        model.planner.readout[-1].weight.zero_()
        model.planner.readout[-1].bias.fill_(0.0)
    clip = audio()
    cfg = DecodeConfig(onset_threshold=0.4, min_gap=0.03)
    assert predict_onsets(model, clip, cfg) == onset_times(generate(model, clip, cfg))
    assert not predict_onsets(model, clip, replace(cfg, onset_threshold=0.6))
