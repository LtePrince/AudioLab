"""Exercise single and batch projection through the public CLI on isolated PGR files."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audiolab.preprocessing import index_collection
from audiolab.types.charts import Note
from audiolab.types.datasets import PROJECTED_INDEX
from audiolab.utils.charts import parse_four_key_pgr

ROOT = Path(__file__).parents[1]
TRACK = "星空_IN"


def _collection(root: Path, track_id: str = TRACK) -> Path:
    folder = root / track_id
    folder.mkdir(parents=True)

    (folder / "info.txt").write_text(
        "Song: music.wav\nChart: chart.json\nLevel: IN Lv.14.7\n",
        encoding="utf-8",
    )
    sf.write(folder / "music.wav", np.zeros(16000), 16000)

    # Both lines start at 0.25 s. At 0.50 s the hold release competes with two taps.
    chart = {
        "formatVersion": 3,
        "offset": 0.125,
        "judgeLineList": [
            {
                "bpm": 120,
                "notesAbove": [
                    {"type": 3, "time": 8, "holdTime": 16, "positionX": -4},
                    {"type": 1, "time": 24, "positionX": -4},
                    {"type": 1, "time": 24, "positionX": -4},
                ],
            },
            {"bpm": 60, "notesBelow": [{"type": 2, "time": 4, "positionX": 4}]},
        ],
    }
    (folder / "chart.json").write_text(json.dumps(chart), encoding="utf-8")
    return index_collection(root)


def _run(*args, success=True):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "script.project_4k", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if success:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0, result.stdout
        assert result.stderr and "Traceback" not in result.stderr, result.stderr


def _read_formatted(path: Path):
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    assert text == json.dumps(data, ensure_ascii=False, indent=2) + "\n", path
    return data


def test_single_and_batch_write_identical_four_key_pgr(tmp_path):
    source = _collection(tmp_path / "rawchart" / "phigros")
    single = tmp_path / "single.json"
    batch = tmp_path / "batch"
    _run("--mode", "single", source, single, "--id", TRACK)
    _run("--mode", "batch", source.parent, batch)

    manifest = _read_formatted(batch / "manifest.json")
    assert manifest["format"] == PROJECTED_INDEX
    assert "split_source" not in manifest
    assert not (batch / "splits.json").exists()
    _read_formatted(batch / "audit.json")
    (row,) = manifest["tracks"]
    assert row["id"] == TRACK and "split" not in row
    assert row["level"] == "IN" and row["difficulty"] == 14.7
    assert (batch / row["audio"]).resolve() == source.parent / TRACK / "music.wav"
    assert not {"events", "event_count", "tokens", "token_ids"}.intersection(row)
    assert not list(batch.rglob("vocabulary.json"))

    (output,) = (batch / "charts").glob("*.json")
    assert output == batch / row["chart"]
    assert output.read_bytes() == single.read_bytes()
    pgr = _read_formatted(single)
    assert set(pgr) == {"formatVersion", "offset", "judgeLineList"}
    assert pgr["offset"] == 0
    chart = parse_four_key_pgr(pgr, row["duration"])
    assert chart.bpm == 120
    assert chart.notes == (
        Note(0.25, 0, "hold", 0.5),
        Note(0.25, 3, "drag"),
        Note(0.5, 0, "tap"),
    )


def test_default_single_mode_reads_projection_settings(tmp_path):
    source = _collection(tmp_path / "rawchart" / "phigros")
    config = tmp_path / "settings.toml"
    config.write_text("[projection]\ncount_releases = false\n", encoding="utf-8")
    output = tmp_path / "single.json"

    _run(source, output, "--id", TRACK, "--config", config, "--bpm", "180")

    chart = parse_four_key_pgr(_read_formatted(output), 1.0)
    assert chart.bpm == 180
    assert chart.notes.count(Note(0.5, 0, "tap")) == 2
    assert chart.notes[0] == Note(0.25, 0, "hold", 0.5)


def test_batch_distinguishes_same_id_in_two_sources(tmp_path):
    first = _collection(tmp_path / "first")
    second = _collection(tmp_path / "second")
    batch = tmp_path / "batch"

    _run("--mode", "batch", first, second, batch)

    rows = _read_formatted(batch / "manifest.json")["tracks"]
    assert len(rows) == len({row["id"] for row in rows}) == 2
    assert len({row["chart"] for row in rows}) == 2
    # Keep both source identities, and preserve the common digest for the splitter.
    assert {row["source"] for row in rows} == {"first", "second"}
    assert {row["source_id"] for row in rows} == {TRACK}
    assert len({row["audio_hash"] for row in rows}) == 1
    assert not (batch / "splits.json").exists()


def test_existing_outputs_are_protected(tmp_path):
    source = _collection(tmp_path / "rawchart" / "phigros")
    single = tmp_path / "existing.json"
    single.write_bytes(b"preserve me")
    batch = tmp_path / "batch"
    batch.mkdir()
    marker = batch / "marker"
    marker.write_bytes(b"preserve me")

    _run(source, single, "--id", TRACK, success=False)
    _run("--mode", "batch", source, batch, success=False)
    _run("--mode", "batch", source, batch, "--replace", success=False)

    assert single.read_bytes() == marker.read_bytes() == b"preserve me"
    assert list(batch.iterdir()) == [marker]


def test_replace_keeps_previous_projection_on_failure(tmp_path):
    source = _collection(tmp_path / "rawchart" / "phigros")
    output = tmp_path / "processed"
    args = ("--mode", "batch", source, output)
    _run(*args)
    _run(*args, "--replace", "--bpm", "150")
    assert not (output / "splits.json").exists()
    manifest = _read_formatted(output / "manifest.json")
    assert manifest["tracks"][0]["bpm"] == 150

    marker = output / "personal-notes.txt"
    marker.write_text("keep")
    _run(*args, "--replace", success=False)
    assert marker.read_text() == "keep"
    marker.unlink()

    (source.parent / TRACK / "chart.json").write_text("{}")
    _run(*args, "--replace", success=False)
    assert _read_formatted(output / "manifest.json") == manifest
    assert not list(tmp_path.glob(".partial-*"))


def test_changed_chart_leaves_no_partial_output(tmp_path):
    first = _collection(tmp_path / "first")
    second = _collection(tmp_path / "second", "changed")
    path = second.parent / "changed" / "chart.json"
    path.write_bytes(path.read_bytes() + b"\n")
    before = set(tmp_path.iterdir())

    _run(second, tmp_path / "single.json", "--id", "changed", success=False)
    _run("--mode", "batch", first, second, tmp_path / "batch", success=False)

    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("options", [("--mode", "single"), ("--mode", "batch", "--id", TRACK)])
def test_id_is_required_only_for_single_mode(tmp_path, options):
    source = _collection(tmp_path / "rawchart" / "phigros")
    output = tmp_path / "out.json"
    _run(*options, source, output, success=False)
    assert not output.exists()


def test_projection_rejects_partition_options_and_corpus_settings(tmp_path):
    source = _collection(tmp_path / "rawchart" / "phigros")
    output = tmp_path / "batch"
    config = tmp_path / "settings.toml"
    config.write_text("[split]\nseed = 42\n")
    _run("--mode", "batch", source, output, "--config", config, success=False)
    _run("--mode", "batch", source, output, "--splits", source, success=False)
    assert not output.exists()


def test_replace_rejects_modified_manifest_and_extra_symlink(tmp_path):
    source = _collection(tmp_path / "rawchart" / "phigros")
    output = tmp_path / "batch"
    args = ("--mode", "batch", source, output)
    _run(*args)
    link = output / "projection" / "unexpected"
    link.symlink_to(source)
    _run(*args, "--replace", success=False)
    assert link.is_symlink() and source.is_file()
    link.unlink()
    manifest = output / "manifest.json"
    data = _read_formatted(manifest)
    data["projection"]["count_releases"] = False
    manifest.write_text(json.dumps(data))
    _run(*args, "--replace", success=False)
    assert json.loads(manifest.read_bytes()) == data


def test_single_export_protects_source_and_linked_directory(tmp_path):
    source = _collection(tmp_path / "rawchart" / "phigros")
    alias = tmp_path / "linked"
    alias.symlink_to(source.parent, target_is_directory=True)
    for root in (source.parent, alias):
        _run(source, root / "preview/single.json", "--id", TRACK, success=False)
    assert not (source.parent / "preview").exists()
    assert index_collection(source.parent, replace=True) == source


def test_ar_explains_three_action_projection_with_track_and_time(tmp_path):
    from audiolab.corpus import build_corpus, build_vocabulary

    source = _collection(tmp_path / "rawchart" / "phigros")
    config = tmp_path / "settings.toml"
    config.write_text("[projection]\ncount_releases = false\n")
    projected = tmp_path / "processed"
    _run("--mode", "batch", source, projected, "--config", config)
    split = tmp_path / "train.json"
    split.write_text(json.dumps({"train": [TRACK]}))
    corpus = tmp_path / "corpus"
    build_corpus([projected], corpus, splits=split)
    with pytest.raises(ValueError, match=rf"{TRACK} at 0\.5s, lane 0: .*count_releases"):
        build_vocabulary(corpus, tmp_path / "vocab")
    assert not (tmp_path / "vocab").exists()
