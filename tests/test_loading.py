from dataclasses import replace
from pathlib import Path

import pytest
import torch

from audiolab.config import Recipe
from audiolab.model.tokenizer import EventTokenizer
from audiolab.training.data.inspection import inspect_dataset
from audiolab.training.data.loader import build_loader
from audiolab.types.charts import Action
from audiolab.types.datasets import EventVocabulary
from audiolab.types.training import ArrangerBatch, EventARBatch, JointBatch, PlannerBatch
from audiolab.utils.datasets import load_vocabulary, open_index

ROOT = Path(__file__).parents[1]


def test_read_index_without_vocabulary_and_separate_supervision(tiny_library):
    ds, v = tiny_library
    index = open_index(ds)
    v.rename(v.with_name("absent"))
    recipe = Recipe.load(ROOT / "configs/smoke.toml")
    for stage, cls in (
        ("planner", PlannerBatch),
        ("arranger", ArrangerBatch),
        ("joint", JointBatch),
    ):
        cfg = replace(recipe, loss=replace(recipe.loss, stage=stage))
        b = next(iter(build_loader(index, cfg, "val")))
        assert isinstance(b, cls)
        assert not hasattr(b, "beats")
        assert hasattr(b, "onsets") == (stage != "arranger")
        assert hasattr(b, "actions") == (stage != "planner")
        assert b.audio.times.dtype == torch.float64
        assert b.audio.mask.dtype == torch.bool
        assert len(b.audio.lengths) == 1
    report = inspect_dataset(ds, recipe, None, True)
    assert report["partitions"]["train"]["grid_collisions"] == 0
    assert report["vocab_size"] is None


def test_unk_hold_and_empty_chart(tiny_library):
    index = open_index(tiny_library[0])
    tok = EventTokenizer(EventVocabulary(((Action(0, "tap"),),)))
    recipe = Recipe.load(ROOT / "configs/smoke-ar.toml")
    dl = build_loader(index, recipe, "train", tokenizer=tok)
    i = next(i for i, t in enumerate(dl.dataset.tracks) if t.id == "chord")
    j = next(i for i, t in enumerate(dl.dataset.tracks) if t.id == "silence")
    batch = dl.collate_fn([dl.dataset[i], dl.dataset[j]])
    assert isinstance(batch, EventARBatch) and not hasattr(batch, "onsets")
    assert not batch.known.any()
    assert batch.can_stop[0].tolist() == [True, False, False, True, True]
    assert batch.has_attack[0].tolist() == [True, True, False, True]
    assert batch.can_stop[1].tolist() == [True, False, False, False, False]
    assert not batch.valid[1].any()


def test_sampler_reproducible_independent_of_workers(tiny_library):
    ds, v = tiny_library
    index = open_index(ds)
    tok = EventTokenizer(load_vocabulary(v, index))
    recipe = Recipe.load(ROOT / "configs/smoke-ar.toml")
    cfg = replace(recipe, loader=replace(recipe.loader, speed_jitter=0.15))
    rows = []
    for n in (0, 1):
        loader = build_loader(
            index, replace(cfg, loader=replace(cfg.loader, workers=n)), "train", tokenizer=tok
        )
        loader.dataset.set_epoch(4)
        assert sorted(sum(list(loader.batch_sampler), [])) == [0, 1, 2]
        batch = next(iter(loader))
        rows.append(batch)
    torch.testing.assert_close(rows[0].event_times, rows[1].event_times)
    torch.testing.assert_close(rows[0].audio.mel, rows[1].audio.mel)
    assert rows[0].audio.durations[0] != 2
    too_small = replace(recipe, loader=replace(recipe.loader, max_frames=1))
    with pytest.raises(ValueError, match="budget"):
        next(iter(build_loader(index, too_small, "train", tokenizer=tok)))


def test_conditional_arranger_cues(tiny_library):
    corpus = open_index(tiny_library[0])
    record = corpus.tracks[0]
    single = replace(corpus, tracks=(replace(record, onsets=(0.251, 0.30, 0.704)),))
    recipe = Recipe.load(ROOT / "configs/smoke.toml")
    with pytest.raises(ValueError):
        build_loader(single, recipe, "train")
    cfg = replace(recipe, loss=replace(recipe.loss, stage="arranger"))
    batch = next(iter(build_loader(single, cfg, "train")))
    assert batch.actions.supervised.tolist() == [[True, False, True]]
    assert batch.actions.counts[0, 1].sum() == 0


def test_audio_frame_anchors_and_real_bounds(tiny_library):
    from audiolab.config import AudioConfig
    from audiolab.model.frontend import LogMelExtractor
    from audiolab.types.models import Audio

    cfg = AudioConfig(sample_rate=16000, window=512, hop=160, n_mels=40)
    f = LogMelExtractor(cfg)
    a = Audio(torch.zeros(16000), 16000, 1.0)
    result = f(a)
    assert result.mel.shape == (100, 40)
    assert result.times[-1].item() == 0.99
    short = LogMelExtractor(replace(cfg, center=False))(Audio(torch.zeros(16), 16000, 0.001))
    assert short.times.tolist() == [0.0005]


def test_composed_transform_preserves_clock_and_predicts_batch_size(tiny_library):
    from audiolab.training.data.transforms import Compose, RandomSpeed
    from audiolab.utils.datasets import read_chart

    corpus = open_index(tiny_library[0])
    recipe = Recipe.load(ROOT / "configs/smoke.toml")
    transform = Compose((RandomSpeed(1.2, 1.2), RandomSpeed(0.8, 1.05)))
    loader = build_loader(corpus, recipe, "train", transform=transform)
    ds = loader.dataset
    i = next(i for i, t in enumerate(ds.tracks) if t.id == "chord")
    track = ds.tracks[i]
    chart = read_chart(track)
    ds.set_epoch(5)
    sample = ds[i]
    duration = sample.audio.duration
    assert duration == ds.output_duration(track) == ds[i].audio.duration
    assert duration != track.duration
    assert ds.extractor.frame_count(duration) == len(sample.audio.mel)
    ratio = duration / chart.duration
    assert sample.onsets == pytest.approx([e.time * ratio for e in chart.events if e.has_attack])
    assert sample.lengths[0, 0].item() == pytest.approx(0.75 * ratio)
    ds.set_epoch(6)
    assert ds[i].audio.duration != duration

    with pytest.raises(ValueError, match="training"):
        build_loader(corpus, recipe, "val", transform=transform)
    with pytest.raises(ValueError, match="training"):
        build_loader(corpus, recipe, "train", transform=transform, audio_only=True)


def test_audio_only_collation_matches_inference_and_skips_labels(tiny_library):
    from audiolab.model.frontend import LogMelExtractor, batch_audio

    corpus = open_index(tiny_library[0])
    recipe = Recipe.load(ROOT / "configs/smoke.toml")
    cfg = replace(recipe, loader=replace(recipe.loader, speed_jitter=0.3))
    audio_only = build_loader(corpus, cfg, "val", audio_only=True)
    (track,) = corpus.subset("val")
    expected = batch_audio([LogMelExtractor(cfg.audio).from_path(track.audio)])
    chart_batch = next(iter(build_loader(corpus, cfg, "val"))).audio
    track.chart.unlink()
    actual = next(iter(audio_only))
    for name in ("mel", "times", "mask", "durations"):
        torch.testing.assert_close(getattr(expected, name), getattr(actual, name))
        torch.testing.assert_close(getattr(expected, name), getattr(chart_batch, name))


def test_cache_verifies_recording_and_excludes_augmented_audio(tiny_library):
    from audiolab.model.frontend import LogMelExtractor
    from audiolab.training.data.transforms import RandomSpeed

    class CountFeatures(LogMelExtractor):
        calls = 0

        def __call__(self, audio):
            self.calls += 1
            return super().__call__(audio)

    corpus = open_index(tiny_library[0])
    recipe = Recipe.load(ROOT / "configs/smoke.toml")
    recipe = replace(recipe, loader=replace(recipe.loader, cache_mb=1))
    extractor = CountFeatures(recipe.audio)
    ds = build_loader(corpus, recipe, "train", extractor=extractor).dataset
    assert ds[0].audio is ds[0].audio
    assert extractor.calls == 1
    augmented = build_loader(
        corpus, recipe, "train", extractor=extractor, transform=RandomSpeed(0.8, 1.2)
    ).dataset
    assert augmented[0].audio is not augmented[0].audio
    assert extractor.calls == 3
    ds.tracks[0].audio.write_bytes(b"changed")
    with pytest.raises(ValueError, match="recording|checksum"):
        ds[0]


def test_sampler_frame_estimate_at_exact_hop_boundary():
    from audiolab.config import AudioConfig
    from audiolab.model.frontend import LogMelExtractor
    from audiolab.types.models import Audio

    cfg = AudioConfig()
    extractor = LogMelExtractor(cfg)
    samples = 13 * cfg.hop
    duration = samples / cfg.sample_rate
    audio = Audio(torch.zeros(samples), cfg.sample_rate, duration)
    assert extractor.frame_count(duration) == len(extractor(audio).mel) == 13
