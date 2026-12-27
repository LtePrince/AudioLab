"""Checks for physical-time AR, including masks, far tails and cached generation."""

from dataclasses import replace

import pytest
import torch

from audiolab.config import DecodeConfig, EventARConfig, LossConfig, Recipe
from audiolab.inference.e2e_ar import HoldConstraints, generate, select_time
from audiolab.model.distributions import GapDistribution
from audiolab.model.e2e_ar import EventAR
from audiolab.model.e2e_ar.attention import TemporalAttention
from audiolab.model.tokenizer import EventTokenizer
from audiolab.training.e2e_ar import configure, loss
from audiolab.types.charts import Action
from audiolab.types.datasets import EventVocabulary
from audiolab.types.models import AudioBatch
from audiolab.types.training import EventARBatch
from audiolab.utils.charts import decode_pgr_v3, encode_pgr_v3


@pytest.fixture
def example():
    torch.manual_seed(17)
    cfg = EventARConfig(
        n_mels=4, dim=12, heads=3, encoder_layers=1, decoder_layers=2, dropout=0.0, mixtures=3
    )
    vocab = EventVocabulary(
        (
            (Action(0, "tap"), Action(0, "drag")),
            (Action(1, "hold_begin"),),
            (Action(1, "hold_end"),),
            (Action(3, "flick"),),
        )
    )
    audio = AudioBatch(
        torch.randn(1, 17, 4),
        torch.arange(17, dtype=torch.double)[None] * 0.02,
        torch.ones(1, 17, dtype=torch.bool),
        torch.tensor([0.34], dtype=torch.double),
    )
    return EventAR(cfg, len(vocab)), audio, EventTokenizer(vocab)


def test_density_conditional_on_total_mass():
    mixture = GapDistribution(
        torch.tensor([0.0, 1.0]), torch.tensor([-1.0, 1.0]), torch.tensor([0.3, 0.8])
    )
    end = torch.tensor(0.6, dtype=torch.double)
    xs = torch.linspace(0, end, 2001, dtype=torch.double)
    integral = torch.trapezoid(mixture.log_prob(xs, end).exp(), xs)
    assert float(integral) == pytest.approx(1, abs=1e-6)
    p = torch.tensor([0.0, 0.02, 0.5, 0.99, 1.0], dtype=torch.double)
    q = mixture.icdf(p, end)
    torch.testing.assert_close(mixture.cdf(q, end), p, atol=1e-8, rtol=0)
    assert float(q[0]) == 0.0 and q[-1] == end
    assert torch.isneginf(mixture.log_prob(end + 0.01, end))
    with pytest.raises(ValueError):
        mixture.icdf(torch.tensor(2.0), end)


def test_truncation_far_tail_and_gradients():
    location = torch.tensor([8.0, 12.0], requires_grad=True)
    spread = torch.tensor([0.3, 0.5], requires_grad=True)
    distribution = GapDistribution(torch.zeros(2), location, spread)
    end = torch.tensor(1e-9, dtype=torch.double)
    median = distribution.icdf(torch.tensor(0.5), end)
    assert 0 < median < end
    assert float(distribution.cdf(median, end).detach()) == pytest.approx(0.5, abs=1e-7)
    log_density = distribution.log_prob(median, end)
    assert log_density.isfinite()
    log_density.backward()
    assert location.grad.isfinite().all() and spread.grad.isfinite().all()


def test_only_event_head_observes_target_times(example):
    model, audio, _ = example
    model.eval()
    tokens = torch.tensor([[model.bos, 0, 1, 2]])
    times = torch.tensor([[0.0, 0.0, 0.13, 0.18]], dtype=torch.double)
    targets = torch.tensor([[0.0, 0.13, 0.18, 0.22]], dtype=torch.double)
    first, logits = model(audio, tokens, times, targets)
    changed, other_logits = model(audio, tokens, times, targets + 0.08)
    assert logits.shape == (1, 4, model.vocab_size + 1)
    torch.testing.assert_close(logits.exp().sum(-1), torch.ones(1, 4))
    # There is no time label for EOS. Even a changed candidate time cannot reveal the end.
    torch.testing.assert_close(logits[..., model.eos], other_logits[..., model.eos])
    assert model.time_head.project.out_features == 3 * model.config.mixtures
    torch.testing.assert_close(first.logits, changed.logits)
    torch.testing.assert_close(first.location, changed.location)
    torch.testing.assert_close(first.scale, changed.scale)
    assert not torch.allclose(logits, other_logits)
    shifted = tokens.clone()
    shifted[:, 1:] = 3
    different, later = model(audio, shifted, times, targets)
    # BOS and a zero-time first event must still be causally separated.
    torch.testing.assert_close(first.logits[:, 0], different.logits[:, 0])
    torch.testing.assert_close(logits[:, 0], later[:, 0])


@torch.no_grad()
def test_incremental_prefix_cache_matches_parallel_even_at_time_zero(example):
    model, audio, _ = example
    model.eval()
    audio = replace(audio, mask=audio.times < 0.18)
    memory = model.encode(audio)
    tokens = torch.tensor([[model.bos, 0, 1, 2]])
    times = torch.tensor([[0.0, 0.0, 0.13, 0.18]], dtype=torch.double)
    targets = torch.tensor([[0.0, 0.13, 0.18, 0.22]], dtype=torch.double)
    hidden = model.decode_prefix(memory, tokens, times, audio.durations)
    remaining = audio.durations[:, None] - times
    logits = model.score_event(hidden, memory, targets, remaining)
    cache = model.create_cache(memory, 4)
    for j in range(4):
        piece = slice(j, j + 1)
        now = model.decode_prefix(memory, tokens[:, piece], times[:, piece], audio.durations, cache)
        torch.testing.assert_close(now, hidden[:, piece], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(
            model.score_event(now, memory, targets[:, piece], remaining[:, piece], cache),
            logits[:, piece],
            atol=2e-6,
            rtol=1e-5,
        )
    with pytest.raises(ValueError, match="free slot"):
        model.decode_prefix(memory, tokens[:, :1], times[:, :1], audio.durations, cache)
    assert model.create_cache(memory, 1).size == 0


def test_bias_attention_chunks_have_same_gradients(example, monkeypatch):
    model, audio, _ = example
    tokens = torch.tensor([[model.bos, 0, 1, 2]])
    times = torch.tensor([[0.0, 0.0, 0.13, 0.18]], dtype=torch.double)

    def one_pass():
        model.zero_grad(set_to_none=True)
        result, logits = model(audio, tokens, times, times + 0.02)
        objective = logits.sum() + result.logits.sum()
        objective.backward()
        return objective.detach(), [
            p.grad.clone() for p in model.parameters() if p.grad is not None
        ]

    ref, grads = one_pass()
    monkeypatch.setattr(TemporalAttention, "score_budget", 8)
    actual, measured = one_pass()
    torch.testing.assert_close(actual, ref)
    for g, h in zip(grads, measured, strict=True):
        torch.testing.assert_close(g, h, atol=1e-5, rtol=1e-5)


def test_oov_hold_preserves_clock_and_final_eos(example):
    model, audio, tokenizer = example
    valid = torch.ones(1, 3, dtype=torch.bool)
    batch = EventARBatch(
        audio,
        torch.tensor([[tokenizer.unknown, 0, 2]]),
        torch.tensor([[0.0, 0.13, 0.22]], dtype=torch.double),
        valid,
        torch.tensor([[False, True, True]]),
        torch.tensor([[True, True, False]]),
        torch.tensor([[True, False, False, True]]),
    )
    config = LossConfig(stage="ar", skip_weight=0.4)
    configure(model, config)
    result = loss(model, batch, config)
    assert result.stats["time"][1] == result.stats["skip"][1] == 2
    assert result.stats["event"][1] == 3  # two known events and EOS
    assert result.stats["eos"][1] == 1
    assert result.stats["oov"][0] == 1
    assert 0 < float(result.stats["skip"][0].detach()) <= 6
    result.loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_empty_chart_has_only_eos_supervision(example):
    model, audio, _ = example
    valid = torch.empty(1, 0, dtype=torch.bool)
    batch = EventARBatch(
        audio,
        torch.empty(1, 0, dtype=torch.long),
        torch.empty(1, 0, dtype=torch.double),
        valid,
        valid,
        valid,
        torch.ones(1, 1, dtype=torch.bool),
    )
    result = loss(model, batch, LossConfig(stage="ar", skip_weight=0.3, history_noise=0.2))
    assert result.stats["time"][1] == 0
    assert result.stats["event"][1] == 1
    assert result.stats["eos"][1] == 1
    torch.testing.assert_close(result.loss, result.stats["eos"][0].double())
    assert result.loss.isfinite()
    result.loss.backward()
    assert model.event_head.eos.weight.grad.norm() > 0
    assert model.time_head.project.weight.grad.count_nonzero() == 0


def test_one_eos_per_chart_at_its_own_length(example):
    model, audio, tokenizer = example
    model.eval()
    assert (model.eos, model.bos, model.unknown) == (
        tokenizer.eos,
        tokenizer.bos,
        tokenizer.unknown,
    )
    audio = AudioBatch(
        audio.mel.repeat(3, 1, 1),
        audio.times.repeat(3, 1),
        audio.mask.repeat(3, 1),
        audio.durations.repeat(3),
    )
    pad = model.bos
    ids = torch.tensor([[0, 3], [3, pad], [pad, pad]])
    times = torch.tensor([[0.0, 0.15], [0.1, 0.0], [0.0, 0.0]], dtype=torch.double)
    valid = ids != pad
    batch = EventARBatch(
        audio, ids, times, valid, valid, valid, torch.nn.functional.pad(valid, (1, 0), value=True)
    )
    result = loss(model, batch, LossConfig(stage="ar"))
    history = torch.nn.functional.pad(ids, (1, 0), value=model.bos)
    _, probs = model(
        audio,
        history,
        torch.nn.functional.pad(times, (1, 0)),
        torch.nn.functional.pad(times, (0, 1)),
    )
    end = -probs[torch.arange(3), [2, 1, 0], model.eos].sum()
    actions = -probs[0, 0, 0] - probs[0, 1, 3] - probs[1, 0, 3]
    torch.testing.assert_close(result.stats["eos"][0], end)
    torch.testing.assert_close(result.stats["event"][0], actions + end)
    # The annotated onset at zero contributes an action, but no gap or overshoot.
    assert result.stats["event"][1] == 6 and result.stats["time"][1] == 2
    assert result.stats["overshoot"][0] == 0
    assert result.stats["eos"][1] == 3
    torch.testing.assert_close(result.loss, (actions + end) / 6 + result.stats["time"][0] / 2)


def test_overshot_history_never_trains_negative_gap(example, monkeypatch):
    model, audio, _ = example
    monkeypatch.setattr(torch, "randn_like", torch.ones_like)
    valid = torch.ones(1, 2, dtype=torch.bool)
    batch = EventARBatch(
        audio,
        torch.tensor([[0, 3]]),
        torch.tensor([[0.1, 0.11]], dtype=torch.double),
        valid,
        valid,
        valid,
        torch.ones(1, 3, dtype=torch.bool),
    )
    config = LossConfig(stage="ar", history_noise=0.12)
    result = loss(model, batch, config)
    assert result.stats["time"][1] == 1 and result.stats["overshoot"][0] == 1
    assert result.loss.isfinite()
    assert loss(model.eval(), batch, config).stats["time"][1] == 2


def test_decoding_policy_is_independent_of_distribution():
    rng = torch.Generator().manual_seed(13)
    initial = rng.get_state()
    gaps = GapDistribution(torch.zeros(1), torch.zeros(1), torch.ones(1))
    settings = DecodeConfig(sample_time=False)
    first = select_time(gaps, 0.0, 1.0, settings, rng)
    low = select_time(gaps, 0.2, 1.0, replace(settings, quantile=0.1), rng)
    high = select_time(gaps, 0.2, 1.0, replace(settings, quantile=0.8), rng)
    assert 0.2 < low < 0.2 + first < high < 1.2
    assert torch.equal(rng.get_state(), initial)


def test_first_event_uses_the_first_random_draw_for_its_positive_gap():
    gaps = GapDistribution(torch.zeros(1), torch.zeros(1), torch.ones(1))
    rng = torch.Generator().manual_seed(13)
    reference = torch.Generator().manual_seed(13)
    p = torch.rand((), dtype=torch.float64, generator=reference)
    first = select_time(gaps, 0.0, 1.0, DecodeConfig(), rng)
    assert 0 < first <= 1
    assert first == gaps.icdf(p, torch.tensor(1.0)).item()
    assert torch.equal(rng.get_state(), reference.get_state())


def test_tiny_first_gap_stays_positive_after_pgr_round_trip(example, monkeypatch):
    model, audio, tokenizer = example
    model.eval()
    gaps = GapDistribution(torch.zeros(1), torch.tensor([-40.0]), torch.ones(1))
    monkeypatch.setattr(model, "predict_time", lambda hidden: gaps)
    scores = iter([[[[0.0, 0.0, 0.0, 1.0, 0.0]]], [[[0.0, 0.0, 0.0, 0.0, 1.0]]]])
    monkeypatch.setattr(model, "score_event", lambda *args: torch.tensor(next(scores)))
    chart = generate(model, audio, tokenizer, DecodeConfig(sample_time=False))
    restored = decode_pgr_v3(encode_pgr_v3(chart), chart.duration)
    assert restored.events[0].time > 0


def test_time_sampling_is_default_seeded_and_independent_of_action_sampling():
    gaps = GapDistribution(torch.zeros(1), torch.zeros(1), torch.ones(1))
    settings = Recipe.load("configs/e2e-ar.toml").decode
    assert settings.sample_time and not settings.sample

    def draw(config):
        rng = torch.Generator().manual_seed(config.seed)
        return [select_time(gaps, 0.2, 1.0, config, rng) for _ in range(5)]

    draws = draw(settings)
    assert len(set(draws)) == 5 and all(0.2 < x <= 1.2 for x in draws)
    assert draws == draw(replace(settings, sample=True, quantile=0.9))
    assert draws != draw(replace(settings, seed=43))
    assert len(set(draw(replace(settings, sample_time=False)))) == 1


def test_generation_constraints_and_safety_limit(example, monkeypatch):
    model, audio, tokenizer = example
    model.eval()
    assert HoldConstraints(tokenizer).allowed(frozenset(), 1).tolist() == [
        True,
        True,
        False,
        True,
        True,
    ]
    assert HoldConstraints(tokenizer).allowed(frozenset({1}), 0).tolist() == [
        False,
        False,
        True,
        False,
        False,
    ]
    cfg = DecodeConfig(max_events=1)
    scores = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 1.0]]])
    monkeypatch.setattr(model, "score_event", lambda *args: scores)
    assert generate(model, audio, tokenizer, cfg).events == ()
    scores[..., 0] = 2.0
    with pytest.raises(RuntimeError, match="max_events"):
        generate(model, audio, tokenizer, cfg)


def test_eos_can_be_the_only_legal_choice():
    tok = EventTokenizer(EventVocabulary(((Action(1, "hold_end"),),)))
    assert HoldConstraints(tok).allowed(frozenset(), 0).tolist() == [False, True]


@pytest.mark.parametrize("sample", [True, False])
def test_generation_releases_hold_before_stopping(example, monkeypatch, sample):
    model, audio, tokenizer = example
    model.eval()

    def event(hidden, memory, times, remaining, cache):
        # EOS wins from step two but must wait until the hold has been released.
        eos = -1000.0 if cache.size == 1 else 2000.0
        return torch.tensor([[[-1000.0, 1000.0, 500.0, -1000.0, eos]]])

    monkeypatch.setattr(model, "score_event", event)
    cfg = DecodeConfig(max_events=2, sample=sample)
    chart = generate(model, audio, tokenizer, cfg)
    assert 0 < chart.events[0].time < chart.events[1].time
    assert chart == generate(model, audio, tokenizer, cfg)
    assert chart == generate(model, audio, tokenizer, replace(cfg, sample=not sample))
    assert chart != generate(model, audio, tokenizer, replace(cfg, seed=43))
    assert tokenizer.encode(chart.events) == (1, 2)


def test_reachability_when_the_frozen_vocabulary_has_no_single_joint_release():
    tokenizer = EventTokenizer(
        EventVocabulary(
            (
                (Action(0, "hold_begin"), Action(1, "hold_begin")),
                (Action(0, "hold_end"),),
                (Action(1, "hold_end"),),
                (Action(2, "hold_begin"),),  # no corresponding release anywhere
                (Action(0, "tap"),),
            )
        )
    )
    transitions = HoldConstraints(tokenizer)
    assert transitions.distance[frozenset({0, 1})] == 2
    assert transitions.allowed(frozenset(), 2).tolist() == [True, False, False, False, True, True]
    assert transitions.allowed(frozenset(), 1).tolist() == [False, False, False, False, True, True]
    assert transitions.allowed(frozenset({0, 1}), 1).tolist() == [
        False,
        True,
        True,
        False,
        False,
        False,
    ]


def test_joint_hold_can_close_in_two_predicted_steps_without_eos_leakage(example, monkeypatch):
    model, audio, _ = example
    tokenizer = EventTokenizer(
        EventVocabulary(
            (
                (Action(0, "hold_begin"), Action(1, "hold_begin")),
                (Action(0, "hold_end"),),
                (Action(1, "hold_end"),),
                (Action(2, "tap"),),
            )
        )
    )
    # The model favors another contact over both releases. The remaining event
    # budget allows exactly two steps after the chord. No release is synthesized.
    model.eval()

    def event(hidden, memory, times, remaining, cache):
        eos = -100.0 if cache.size == 1 else 100.0
        return torch.tensor([[[20.0, 5.0, 6.0, 9.0, eos]]])

    monkeypatch.setattr(model, "score_event", event)
    chart = generate(model, audio, tokenizer, DecodeConfig(max_events=3))
    assert tokenizer.encode(chart.events) == (0, 2, 1)
    with pytest.raises(RuntimeError, match="remaining budget"):
        HoldConstraints(tokenizer).allowed(frozenset({0, 1}), 0)
