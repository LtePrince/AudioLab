"""Continuous difficulty conditioning, train-only statistics, and per-request caching."""

from dataclasses import replace

import pytest
import torch

from audiolab.config import EventARConfig, Recipe
from audiolab.model.conditioning import AdaLN
from audiolab.model.e2e_ar import EventAR
from audiolab.model.tokenizer import EventTokenizer
from audiolab.runtime.device import to_device
from audiolab.training.data.difficulty import difficulty_stats
from audiolab.training.data.inspection import inspect_dataset
from audiolab.training.data.loader import build_loader
from audiolab.training.e2e_ar import fit_difficulty, loss
from audiolab.types.models import AudioBatch
from audiolab.utils.datasets import load_vocabulary, open_index


def test_versioned_ar_recipe():
    base = Recipe.load("configs/e2e-ar.toml")
    conditioned = Recipe.load("configs/training/e2e-ar/adaln.toml")
    assert conditioned == replace(
        base, model=replace(base.model, difficulty_embedding="mlp", difficulty_fusion="adaln")
    )
    assert not any(k.startswith("difficulty") for k in base.as_dict()["model"])
    for recipe in (base, conditioned):
        assert Recipe.from_dict(recipe.as_dict()) == recipe
    for changes in [
        {"difficulty_embedding": "mlp"},
        {"difficulty_fusion": "adaln"},
        {"difficulty_dim": 0},
        {"difficulty_dim": 16},
    ]:
        with pytest.raises(ValueError, match="difficulty"):
            replace(base.model, **changes)
    v1, v2 = (EventAR(recipe.model, 284) for recipe in (base, conditioned))
    assert sum(p.numel() for p in v1.parameters()) == 1_597_522
    assert sum(p.numel() for p in v2.parameters()) == 1_672_370
    assert sum(isinstance(m, AdaLN) for m in v2.modules()) == 9
    assert not any("difficulty" in k or "modulation" in k for k in v1.state_dict())
    with pytest.raises(RuntimeError):
        v2.load_state_dict(v1.state_dict(), strict=True)


def test_adaln_broadcasts_per_chart_over_time():
    norm = AdaLN(4)
    assert norm.weight is None and norm.bias is None
    x = torch.randn(2, 5, 4)
    scale, shift = torch.randn(2, 2, 1, 4)
    ref = torch.nn.functional.layer_norm(x, (4,))
    torch.testing.assert_close(norm(x, torch.cat((scale, shift), -1)), ref * (1 + scale) + shift)


@torch.no_grad()
def test_requests_cache_independent_modulations_and_match_full_prefix():
    torch.manual_seed(7)
    cfg = EventARConfig(
        n_mels=4,
        dim=12,
        heads=3,
        encoder_layers=1,
        decoder_layers=2,
        dropout=0.0,
        difficulty_embedding="mlp",
        difficulty_fusion="adaln",
        difficulty_dim=8,
    )
    model = EventAR(cfg, 4).eval()
    audio = AudioBatch(
        torch.randn(1, 17, 4),
        torch.arange(17, dtype=torch.double)[None] * 0.02,
        torch.ones(1, 17, dtype=torch.bool),
        torch.tensor([0.34], dtype=torch.double),
    )
    memory = model.encode(audio)
    inputs = (
        torch.tensor([[model.bos, 0, 1, 2]]),
        torch.tensor([[0.0, 0.0, 0.13, 0.18]], dtype=torch.double),
    )
    ratings = (torch.tensor([11.6]), torch.tensor([15.3]))

    def prefix(rating):
        return model.decode_prefix(memory, *inputs, audio.durations, difficulty=rating)

    for invalid in (None, ratings[0][:, None], torch.tensor([-1.0]), torch.tensor([float("nan")])):
        with pytest.raises(ValueError, match="difficulty"):
            prefix(invalid)
    torch.testing.assert_close(prefix(ratings[0]), prefix(ratings[1]), rtol=0, atol=0)
    for layer in model.decoder.layers:
        assert not layer.modulation.weight.any() and not layer.modulation.bias.any()
        torch.nn.init.normal_(layer.modulation.weight, std=0.05)
    expected = [prefix(rating) for rating in ratings]
    assert not torch.allclose(*expected)
    calls = []
    hook = model.decoder.difficulty.register_forward_hook(
        lambda _, args, out: calls.append(args[0].item())
    )
    caches = [model.create_cache(memory, 4, difficulty=rating) for rating in ratings]
    for j in range(4):
        step = tuple(x[:, j : j + 1] for x in inputs)
        for cache, full in zip(caches, expected, strict=True):
            now = model.decode_prefix(memory, *step, audio.durations, cache)
            torch.testing.assert_close(now, full[:, j : j + 1], atol=2e-6, rtol=1e-5)
    hook.remove()
    assert calls == [x.item() for x in ratings]
    with pytest.raises(ValueError, match="creating the decoding cache"):
        model.decode_prefix(memory, *step, audio.durations, caches[0], difficulty=ratings[1])


def test_training_ratings_from_train_only_and_gradients(rated_library):
    ds, vocab = rated_library
    corpus = open_index(ds)
    tokenizer = EventTokenizer(load_vocabulary(vocab, corpus))
    base = Recipe.load("configs/smoke-ar.toml")
    cfg = replace(
        base, model=replace(base.model, difficulty_embedding="mlp", difficulty_fusion="adaln")
    )
    stats = inspect_dataset(ds, cfg, vocab)["difficulty"]
    assert stats == pytest.approx({"mean": 14.0, "std": (8 / 3) ** 0.5})
    train = corpus.subset("train")
    with pytest.raises(ValueError, match="training tracks only"):
        difficulty_stats(corpus.tracks)
    assert difficulty_stats(train[:1]) == (train[0].difficulty, 1.0)
    for invalid in (None, -1, float("inf"), float("nan"), True, 10**500):
        missing = replace(train[0], difficulty=invalid)
        with pytest.raises(ValueError, match=f"{missing.id}.*difficulty"):
            build_loader(replace(corpus, tracks=(missing,)), cfg, "train", tokenizer=tokenizer)
    model = EventAR(cfg.model, len(tokenizer))
    fit_difficulty(model, train)
    embedding = model.decoder.difficulty
    assert embedding.mean.item() == stats["mean"]
    assert embedding.std.item() == pytest.approx(stats["std"])
    unconditioned = build_loader(corpus, base, "train", tokenizer=tokenizer)
    assert next(iter(unconditioned)).difficulty is None
    loader = build_loader(corpus, cfg, "train", tokenizer=tokenizer)
    batches = [to_device(batch, "cpu") for batch in loader]
    assert sorted(torch.cat([b.difficulty for b in batches]).tolist()) == [12, 14, 16]
    batch = max(batches, key=lambda b: b.valid.sum())
    loss(model, batch, cfg.loss).loss.backward()
    projection = model.decoder.layers[0].modulation
    assert projection.weight.grad.abs().sum() > 0
    # Zero initialization delays gradients to the MLP until the projections change.
    assert not embedding.mlp[0].weight.grad.any()
    torch.nn.init.normal_(projection.weight, std=0.01)
    loss(model, batch, cfg.loss).loss.backward()
    assert embedding.mlp[0].weight.grad.abs().sum() > 0
