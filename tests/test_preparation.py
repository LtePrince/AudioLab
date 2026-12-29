import json
import subprocess
import sys
from pathlib import Path

import pytest

from audiolab.corpus import (
    CorpusBuilder,
    CorpusConfig,
    FilterSettings,
    SplitSettings,
    VocabularyBuilder,
    VocabularySettings,
    augment,
    build_corpus,
    build_vocabulary,
)
from audiolab.corpus.splitting import assign_splits
from audiolab.preprocessing import ProjectionSettings, generate_synthetic, project_4k, project_freex
from audiolab.types.charts import Action, Event, Note, from_notes
from audiolab.utils.datasets import (
    load_vocabulary,
    open_index,
    read_chart,
    read_projected,
    verify_audio,
)


def _prepare(raw, output):
    projected = output.with_name(output.name + "-projected")
    project_4k([raw], projected)
    return build_corpus([projected], output)


def test_projection_keeps_model_events_out_of_the_dataset(tmp_path, monkeypatch):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    data = json.loads(raw.read_bytes())
    data["tracks"][0].update(events=[{}], event_count=999, tokens=[3], token_ids=[3])
    raw.write_text(json.dumps(data))

    def reject_event(*args, **kwargs):
        pytest.fail("projection must keep complete notes until training reads a chart")

    monkeypatch.setattr(Event, "__post_init__", reject_event)
    output = tmp_path / "data"
    project_4k([raw], output)
    assert not (output / "splits.json").exists()

    row = json.loads((output / "manifest.json").read_bytes())["tracks"][0]
    assert row["timestamp_count"] == row["note_count"] == 3
    assert not {"events", "event_count", "tokens", "token_ids"}.intersection(row)


def test_invalid_onsets_abort_publication(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    data = json.loads(raw.read_bytes())
    data["tracks"][0].update(onsets=[0.2, 0.1], oof_source="fold-1")
    raw.write_text(json.dumps(data))

    output = tmp_path / "data"
    with pytest.raises(ValueError, match="out-of-fold"):
        _prepare(raw, output)
    assert not output.exists()


def test_split_follows_transitive_recording_and_audio_links():
    tracks = [
        {"id": "a", "source_id": "a", "recording": "one", "audio_hash": "original"},
        {"id": "b", "source_id": "b", "recording": "one", "audio_hash": "encoded"},
        {"id": "c", "source_id": "c", "recording": "two", "audio_hash": "encoded"},
    ]
    settings = SplitSettings(val_percent=0, test_percent=0)
    for rows in (tracks, tracks[::-1]):
        splits = assign_splits(rows, settings, {"test": ["c"]})
        assert sorted(splits["test"]) == ["a", "b", "c"]

    with pytest.raises(ValueError, match="conflicting splits"):
        assign_splits(tracks, settings, {"train": ["a"], "test": ["c"]})


def test_first_build_and_multiple_vocabularies(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    root = tmp_path / "standard"
    projected = tmp_path / "projected"
    summary = project_4k([raw], projected)
    assert summary["tracks"] == 5 and summary["removed"] == 0
    with pytest.raises(ValueError):
        open_index(projected)
    before = (projected / "manifest.json").read_bytes()
    result = build_corpus([projected], root)
    assert result["split_sizes"] == {"train": 3, "val": 1, "test": 1}
    assert {p.name for p in root.iterdir()} == {"manifest.json", "splits.json"}
    assert (projected / "manifest.json").read_bytes() == before
    corpus = open_index(root)
    assert corpus.tracks[0].chart.parent == projected / "charts"
    assert corpus.tracks[0].audio.parent == raw.parent
    assert corpus.subset("train")[0].id == "three"
    assert len(read_chart(corpus.tracks[0]).events) == 3
    assert not (root / "vocabulary.json").exists()
    first = tmp_path / "a"
    second = tmp_path / "b"
    build_vocabulary(root, first)
    build_vocabulary(root, second, VocabularySettings(max_size=2))
    big = load_vocabulary(first, corpus)
    assert len(big) > len(load_vocabulary(second, corpus)) == 2
    assert open_index(root).fingerprint == corpus.fingerprint
    with pytest.raises(FileExistsError):
        build_vocabulary(root, first)
    with pytest.raises(ValueError):
        open_index(raw)
    project_freex([raw], tmp_path / "fx")
    with pytest.raises(ValueError):
        open_index(tmp_path / "fx")


def test_lazy_read_membership_and_integrity(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    root = tmp_path / "data"
    _prepare(raw, root)
    corpus = open_index(root)
    record = corpus.subset("test")[0]
    vocab = VocabularyBuilder().build(corpus)
    record.chart.write_text("{}")
    record.audio.write_bytes(b"changed")
    assert VocabularyBuilder().build(corpus) == vocab
    assert open_index(root).fingerprint == corpus.fingerprint
    assert read_chart(corpus.subset("train")[0]).events
    with pytest.raises(ValueError, match="checksum"):
        read_chart(record)
    with pytest.raises(ValueError):
        verify_audio(record)
    (root / "splits.json").write_text('{"train":[],"val":[],"test":[]}')
    with pytest.raises(ValueError, match="changed"):
        open_index(root)


def test_recording_leakage_aborts_publication(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    data = json.loads(raw.read_bytes())
    for row in data["tracks"]:
        row["recording"] = "same-reencoded"
    raw.write_text(json.dumps(data))
    target = tmp_path / "data"
    with pytest.raises(ValueError, match="recording"):
        _prepare(raw, target)
    assert not target.exists()


def test_id_stability_and_validation_subset_cannot_affect_words(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    data = json.loads(raw.read_bytes())
    _prepare(raw, tmp_path / "a")
    a = build_vocabulary(tmp_path / "a", tmp_path / "va")
    data["tracks"] = list(reversed([r for r in data["tracks"] if r["split"] != "test"]))
    raw.write_text(json.dumps(data))
    _prepare(raw, tmp_path / "b")
    b = build_vocabulary(tmp_path / "b", tmp_path / "vb")
    assert a["fingerprint"] == b["fingerprint"]
    assert open_index(tmp_path / "a").fingerprint != open_index(tmp_path / "b").fingerprint
    assert (
        load_vocabulary(tmp_path / "va", open_index(tmp_path / "b")).fingerprint == b["fingerprint"]
    )
    vocab_file = tmp_path / "vb" / "vocabulary.json"
    values = json.loads(vocab_file.read_bytes())
    values["entries"].reverse()
    vocab_file.write_text(json.dumps(values))
    with pytest.raises(ValueError):
        load_vocabulary(vocab_file)


def test_existing_split_survives_new_sources(tmp_path):
    raw = generate_synthetic(tmp_path / "synthetic")
    base = tmp_path / "base"
    projected = tmp_path / "projected"
    project_4k([raw], projected)
    build_corpus([projected], base)
    derived = augment(base, tmp_path / "extra", 0.8)
    assert all(t["split"] == "train" for t in read_projected(derived).tracks)
    merged = tmp_path / "both"
    build_corpus([projected, derived], merged, splits=base / "manifest.json")
    after = open_index(merged)
    partition = {t.recording: t.split for t in after.tracks}
    assert all(partition[t.recording] == t.split for t in open_index(base).tracks)
    assert len(after.subset("train")) == 6


def test_filter_and_split_strategy_reuse_projection(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    data = json.loads(raw.read_bytes())
    for row in data["tracks"]:
        row["level"] = "IN" if row["id"] in {"three", "chord", "spaced"} else "EZ"
        row["style"] = "chosen" if row["id"] != "chord" else "other"
    del data["tracks"][0]["split"]
    raw.write_text(json.dumps(data))
    projected = tmp_path / "processed"
    project_4k([raw], projected)
    projection = read_projected(projected)
    config = CorpusConfig(filter=FilterSettings(levels=("IN",), styles=("chosen",)))

    class AllTest:
        algorithm = "all-test"

        def split(self, pool, settings):
            # The fixed validation track and filtered tracks must never reach the strategy.
            assert len(pool.groups) == 1
            assert len(pool.fixed["val"]) == 1
            return {next(iter(pool.groups)): "test"}

    output = tmp_path / "corpus"
    CorpusBuilder(config, AllTest()).build([projected], output)
    corpus = open_index(output)
    assert {t.id: t.split for t in corpus.tracks} == {"three": "test", "spaced": "val"}
    assert read_projected(projected) == projection
    with pytest.raises(ValueError, match="no tracks"):
        build_corpus(
            [projected], tmp_path / "none", CorpusConfig(filter=FilterSettings(levels=("AT",)))
        )


def test_strategy_cannot_override_fixed_or_drop_groups():
    class Invalid:
        def split(self, pool, settings):
            return {"locked": "test"}

    rows = [
        {"id": "a", "source_id": "a", "recording": "locked", "audio_hash": "a"},
        {"id": "b", "source_id": "b", "recording": "free", "audio_hash": "b"},
    ]
    with pytest.raises(ValueError, match="strategy"):
        assign_splits(rows, SplitSettings(), {"val": ["a"]}, strategy=Invalid())


def test_single_action_corpus_reuses_splits_and_rebuilds_vocabulary(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    original = tmp_path / "original"
    _prepare(raw, original)
    # The original corpus is now the only source of split assignments.
    data = json.loads(raw.read_bytes())
    for row in data["tracks"]:
        del row["split"]
    raw.write_text(json.dumps(data))
    projected, corpus = tmp_path / "single", tmp_path / "corpus"
    summary = project_4k([raw], projected, ProjectionSettings(max_actions_per_lane=1))
    assert summary["removed"] == 2
    build_corpus([projected], corpus, splits=original)
    assert (corpus / "splits.json").read_bytes() == (original / "splits.json").read_bytes()
    vocab = VocabularyBuilder().build(open_index(corpus))
    assert (Action(0, "hold_begin"),) in vocab.entries
    assert (Action(0, "hold_end"),) in vocab.entries
    assert all(len({a.lane for a in word}) == len(word) for word in vocab.entries)


def test_ar_explains_three_action_projection_with_track_and_time(tmp_path, monkeypatch):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    corpus = tmp_path / "corpus"
    _prepare(raw, corpus)
    invalid = from_notes(
        [Note(0.25, 0, "hold", 0.5), Note(0.5, 0, "tap"), Note(0.5, 0, "tap")], 1.0
    )
    monkeypatch.setattr("audiolab.corpus.vocabulary.read_chart", lambda track: invalid)
    with pytest.raises(ValueError, match=r"three at 0\.5s, lane 0: .*including releases"):
        build_vocabulary(corpus, tmp_path / "vocab")
    assert not (tmp_path / "vocab").exists()


def test_incompatible_or_tampered_projection_cannot_publish(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    a, b = tmp_path / "a", tmp_path / "b"
    project_4k([raw], a)
    project_4k([raw], b, ProjectionSettings(max_actions_per_lane=1))
    output = tmp_path / "corpus"
    with pytest.raises(ValueError, match="incompatible"):
        build_corpus([a, b], output)
    chart = a / read_projected(a).tracks[0]["chart"]
    chart.write_bytes(b"{}")
    with pytest.raises(ValueError, match="checksum"):
        build_corpus([a], output)
    assert not output.exists()
    assert not list(tmp_path.glob(".partial-*"))


def test_replace_reuses_own_partition_and_protects_extra_files(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    projected, corpus = tmp_path / "processed", tmp_path / "corpus"
    project_4k([raw], projected)
    build_corpus([projected], corpus)
    original = (corpus / "splits.json").read_bytes()
    build_corpus([projected], corpus, splits=corpus, replace=True)
    assert original == (corpus / "splits.json").read_bytes()

    before = (corpus / "manifest.json").read_bytes()
    extra = corpus / "notes.txt"
    extra.write_text("preserve")
    with pytest.raises(ValueError, match="unexpected files"):
        build_corpus([projected], corpus, replace=True)
    assert extra.read_text() == "preserve"
    extra.unlink()

    fixed = tmp_path / "fixed.json"
    fixed.write_text('{"test":["three"]}')
    with pytest.raises(ValueError, match="conflicting"):
        build_corpus([projected], corpus, replace=True, splits=fixed)
    assert (corpus / "manifest.json").read_bytes() == before
    assert not list(tmp_path.glob(".partial-*"))


def test_augmentation_preserves_out_of_fold_cues_and_labels(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    data = json.loads(raw.read_bytes())
    data["tracks"][0].update(level="HD", difficulty=9.1, onsets=[0.2, 0.4], oof_source="fold-1")
    raw.write_text(json.dumps(data))
    corpus = tmp_path / "corpus"
    _prepare(raw, corpus)
    variants = augment(corpus, tmp_path / "aug", 1.25)
    build_corpus([variants], tmp_path / "aug-corpus")
    track = open_index(tmp_path / "aug-corpus").tracks[0]
    assert track.parent == "three" and track.onsets == pytest.approx([0.16, 0.32])
    assert (track.oof_source, track.level, track.difficulty) == ("fold-1", "HD", 9.1)
    assert read_chart(track).events[0].time == pytest.approx(0.2)


def test_corpus_command_line_and_independent_config_files(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    projected = tmp_path / "processed"
    project_4k([raw], projected)
    root = Path(__file__).parents[1]

    def run(module, *args, success=True):
        result = subprocess.run(
            [sys.executable, "-B", "-m", f"script.{module}", *args],
            capture_output=True,
            text=True,
            cwd=root,
        )
        assert (result.returncode == 0) == success, result.stderr
        assert "Traceback" not in result.stderr
        return result.stdout

    corpus = tmp_path / "corpus"
    summary = run("build_corpus", projected, corpus)
    assert json.loads(summary)["tracks"] == 5
    config = tmp_path / "vocab.toml"
    config.write_text("[vocabulary]\nmax_size = 2\n")
    vocab = tmp_path / "vocab"
    summary = run("build_vocabulary", corpus, vocab, "--config", config)
    assert json.loads(summary)["entries"] == 2
    run("build_corpus", projected, tmp_path / "bad", "--config", config, success=False)
    run("augment", corpus, tmp_path / "extra", "--speed", "0.8")
    assert len(read_projected(tmp_path / "extra").tracks) == 3


@pytest.mark.parametrize(
    "body",
    [
        "[split]\nval_percent=101",
        "[filter]\nlevels='IN'",
        "[filter]\nstyles=[1]",
        "[projection]\ncount_releases=true",
    ],
)
def test_invalid_corpus_configs(tmp_path, body):
    path = tmp_path / "config.toml"
    path.write_text(body)
    with pytest.raises(ValueError):
        CorpusConfig.load(path)


def test_multiple_projections_disambiguate_track_ids_and_link_audio(tmp_path):
    projected = []
    for origin in ("first", "second"):
        raw = generate_synthetic(tmp_path / origin)
        data = json.loads(raw.read_bytes())
        data["source"] = origin
        for row in data["tracks"]:
            del row["split"]
        raw.write_text(json.dumps(data))
        projected.append(tmp_path / f"{origin}-4k")
        project_4k([raw], projected[-1])

    output = tmp_path / "corpus"
    fixed = tmp_path / "fixed.json"
    fixed.write_text('{"test":["three"]}')
    with pytest.raises(ValueError, match="ambiguous"):
        build_corpus(projected, output, splits=fixed)
    fixed.write_text('{"test":["first:three"]}')
    config = CorpusConfig(split=SplitSettings(val_percent=0, test_percent=0))
    summary = build_corpus(projected, output, config, splits=fixed)
    assert summary["split_sizes"] == {"train": 8, "val": 0, "test": 2}
    corpus = open_index(output)
    assert {track.id for track in corpus.subset("test")} == {"first:three", "second:three"}
    assert {t.chart.parent for t in corpus.tracks} == {p / "charts" for p in projected}
