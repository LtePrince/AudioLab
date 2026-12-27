"""Paired interventions use the same waveform clock, decoder and reference history."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from audiolab.config import Recipe
from audiolab.config.evaluation import CONDITIONS, EvaluationConfig
from audiolab.evaluation.diagnostics import (
    condition_audio,
    evaluate_teacher,
    summarize_teacher,
    supports_teacher,
)
from audiolab.evaluation.metrics.audio import compute
from audiolab.model import build_model
from audiolab.runtime.benchmark.generation import generate
from audiolab.runtime.predict import Predictor
from audiolab.training.data.collator import EventARCollator
from audiolab.training.data.dataset import EventARDataset
from audiolab.training.e2e_ar import loss
from audiolab.types.charts import Action, Chart, Event
from audiolab.types.datasets import EventVocabulary
from audiolab.types.evaluation import EvaluationSample
from audiolab.types.models import Audio
from audiolab.utils.datasets import load_vocabulary, open_index


def _predictor(stage, vocab=None):
    cfg = Recipe.load("configs/smoke-ar.toml" if stage == "ar" else "configs/smoke.toml")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = build_model(cfg.model, vocab).eval()
    predictor = Predictor.__new__(Predictor)
    predictor.item = {"stage": stage}
    predictor.device = torch.device("cpu")
    predictor._bind(model, cfg, vocab)
    return predictor


def test_interventions_keep_clock_and_do_not_wrap_or_mutate():
    audio = Audio(torch.arange(1, 11), sample_rate=10, duration=1.0)
    config = EvaluationConfig(audio_shift_seconds=0.2)
    assert condition_audio(audio, "matched", config=config) is audio
    for name, expected in [
        ("silence", [0] * 10),
        ("shifted", [0, 0, 1, 2, 3, 4, 5, 6, 7, 8]),
        ("masked", [1, 2, 3, 4, 0, 0, 7, 8, 9, 10]),
        ("mismatched", [3, 4, 5, 0, 0, 0, 0, 0, 0, 0]),
    ]:
        other = Audio(torch.tensor([3, 4, 5]), 10, 0.3)
        result = condition_audio(audio, name, config=config, other=other)
        assert result.samples.tolist() == expected
        assert (result.duration, result.sample_rate) == (audio.duration, audio.sample_rate)
    early = condition_audio(audio, "shifted", config=replace(config, audio_shift_seconds=-0.2))
    assert early.samples.tolist() == [3, 4, 5, 6, 7, 8, 9, 10, 0, 0]
    assert audio.samples.tolist() == list(range(1, 11))


def test_paired_benefit_has_reference_direction_and_local_support():
    def taps(lane, *times):
        return Chart(4, tuple(Event(t, (Action(lane, "tap"),)) for t in times))

    ref = taps(0, 1, 2)
    matched = {"event": 2, "n_event": 2, "time": -3, "n_time": 1, "eos": 1, "n_eos": 1}
    teacher = {"matched": matched, "silence": dict(matched, event=4, time=-1)}
    sample = EvaluationSample(
        ref,
        ref,
        controls={
            "silence": taps(0),
            "mismatched": taps(1, 1, 2),
            "shifted": taps(0, 2, 3),
            "masked": taps(0, 1),
        },
        teacher=teacher,
    )
    values = compute(sample, EvaluationConfig()).values
    assert values["silence_f1_gain"] == 1
    assert values["silence_time_nll_gain"] == 2
    assert values["silence_event_nll_gain"] == 1
    assert values["mismatched_f1_gain"] == 0 and values["mismatched_event_f1_gain"] == 1
    assert values["masked_f1_gain"] == pytest.approx(1 / 3)
    assert values["masked_local_f1_gain"] == 1
    assert values["shifted_f1_gain"] == 0.5 and values["shifted_realigned_f1"] == 1
    assert values["mean_f1_gain"] == pytest.approx((1 + 0.5 + 1 / 3) / 4)
    assert compute(EvaluationSample(ref, ref), EvaluationConfig()).values == {}


def test_reference_prefix_matches_objective_and_handles_empty_charts(tiny_library):
    ds, vocab = tiny_library
    corpus = open_index(ds)
    p = _predictor("ar", load_vocabulary(vocab, corpus))
    train = sorted(corpus.subset("train"), key=lambda t: t.timestamp_count)
    empty, track, other = train
    dataset = EventARDataset((track,), p.extractor, tokenizer=p.tokenizer)
    batch = EventARCollator(p.tokenizer.bos)([dataset[0]])
    with torch.no_grad():
        objective = loss(p.model, batch, p.recipe.loss)
    config = EvaluationConfig()
    before = torch.get_rng_state()
    rows = {
        name: evaluate_teacher(p, track, condition=name, other=other, config=config)
        for name in CONDITIONS
    }
    assert torch.equal(before, torch.get_rng_state())
    assert not p.model._forward_hooks
    assert len({row["n_time"] for row in rows.values()}) == 1
    assert rows["matched"]["step_loss"] == pytest.approx(objective.loss.item())
    for key, (num, den) in objective.stats.items():
        assert rows["matched"][key] == pytest.approx(num.item())
        assert rows["matched"]["n_" + key] == den.item()
    zero = evaluate_teacher(p, empty, config=config)
    summary = summarize_teacher({"empty": zero})
    assert summary["time"] is None and summary["top5"] is None
    assert summary["event"] == summary["eos"]
    both = summarize_teacher({"empty": zero, "song": rows["matched"]})
    assert both["examples"] == 2 and both["known"] == track.timestamp_count
    assert both["time"] == pytest.approx(rows["matched"]["time"] / track.timestamp_count)
    assert 0 <= both["time25"] <= both["time50"] <= 1
    for invalid in (track, corpus.subset("val")[0], None):
        with pytest.raises(ValueError, match="same split"):
            evaluate_teacher(p, track, condition="mismatched", other=invalid, config=config)


def test_traced_decoding_preserves_sampling_and_reports_mandatory_release(
    tiny_library, monkeypatch
):
    vocab = EventVocabulary(
        ((Action(1, "hold_begin"),), (Action(1, "hold_end"),), (Action(0, "tap"),))
    )
    p = _predictor("ar", vocab)
    train = sorted(open_index(tiny_library[0]).subset("train"), key=lambda t: t.timestamp_count)
    track, other = train[1:]

    def logits(hidden, memory, times, remaining, cache):
        eos = -1000.0 if cache.size == 1 else 2000.0
        return torch.tensor([[[1000.0, 0.0, 200.0, eos]]])

    monkeypatch.setattr(p.model, "score_event", logits)
    decode = replace(p.recipe.decode, max_events=2, sample=True)
    expected = p(track.audio, decode)
    for condition in CONDITIONS:
        chart, trace = generate(
            p, track, decode, config=EvaluationConfig(), condition=condition, other=other
        )
        if condition == "matched":
            assert chart == expected
        assert trace.termination_reason == "eos"
        assert trace.generated_events == 2 and trace.eos_time == chart.events[-1].time
        assert trace.constrained_steps == trace.forced_release_count == 1
        assert trace.elapsed_seconds >= 0


def test_two_stage_has_no_ar_teacher_or_trace(tiny_library):
    track = open_index(tiny_library[0]).subset("val")[0]
    cfg = EvaluationConfig()
    for stage in ("planner", "joint", "arranger"):
        p = _predictor(stage)
        assert not supports_teacher(p)
        with pytest.raises(ValueError, match="AR checkpoint"):
            evaluate_teacher(SimpleNamespace(item=p.item), track, config=cfg)
        cues = (0.1, 1.0) if stage == "arranger" else None
        prediction, trace = generate(p, track, p.recipe.decode, onsets=cues, config=cfg)
        expected = p.onsets(track.audio) if stage == "planner" else p(track.audio, onsets=cues)
        assert prediction == expected and trace is None


def test_teacher_counts_unknown_and_origin_labels_separately(tiny_library, monkeypatch):
    p = _predictor("ar", EventVocabulary(((Action(0, "tap"),),)))
    track = open_index(tiny_library[0]).subset("val")[0]
    ref = Chart(track.duration, (Event(0, (Action(0, "tap"),)), Event(0.7, (Action(1, "tap"),))))
    monkeypatch.setattr("audiolab.training.data.dataset.base.read_chart", lambda track: ref)
    raw = evaluate_teacher(p, track, config=EvaluationConfig())
    assert raw["known"] == raw["oov"] == raw["n_time"] == 1
    assert raw["n_event"] == 2  # one known event and one EOS
    assert raw["top5"] == 1
    summary = summarize_teacher({track.id: raw})
    assert summary["all_tokens"] == 2
    assert summary["oov"] == 0.5


def test_duration_exit_does_not_imply_eos(tiny_library, monkeypatch):
    p = _predictor("ar", EventVocabulary(((Action(0, "tap"),),)))
    track = open_index(tiny_library[0]).subset("val")[0]
    monkeypatch.setattr(
        "audiolab.inference.e2e_ar.select_time", lambda dist, now, left, cfg, rng: now + left
    )
    monkeypatch.setattr(p.model, "score_event", lambda *args: torch.tensor([[[1.0, 0.0]]]))
    chart, trace = generate(p, track, p.recipe.decode, config=EvaluationConfig())
    assert trace.termination_reason == "duration" and trace.eos_time is None
    assert trace.generated_events == 1 and chart.events[0].time == track.duration
    monkeypatch.setattr(p.model, "score_event", lambda *args: torch.tensor([[[0.0, 1.0]]]))
    chart, trace = generate(p, track, p.recipe.decode, config=EvaluationConfig())
    assert trace.termination_reason == "eos" and trace.eos_time == 0
    assert trace.generated_events == 0 and chart.events == ()
