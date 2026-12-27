import json
import sys

import numpy as np
import pytest
import soundfile as sf

from audiolab.corpus import augment, build_corpus
from audiolab.preprocessing import generate_synthetic, index_collection, project_4k, project_freex
from audiolab.types.charts import Chart
from audiolab.utils.charts import encode_pgr_v3
from audiolab.utils.datasets import open_index, read_chart
from audiolab.utils.files import file_hash
from script.index_collection import main as index_main


def _raw(root, name="song"):
    folder = root / name
    folder.mkdir(parents=True)
    path = folder / "info.txt"
    path.write_text("Name: song\nChart: chart.json\nSong: music.wav\nPicture: cover.png")
    sf.write(folder / "music.wav", np.ones(22050), 22050)
    (folder / "cover.png").write_bytes(b"picture")
    (folder / "chart.json").write_text(json.dumps(encode_pgr_v3(Chart(1.0, ()))))
    return folder


def test_cli_indexes_both_default_collections(tmp_path, monkeypatch):
    root = tmp_path / "datasets" / "rawchart"
    _raw(root / "phigros")
    (root / "outsources").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["script.index_collection"])
    index_main()

    for name, ids in (("phigros", ["song"]), ("outsources", [])):
        manifest = json.loads((root / name / "manifest.json").read_bytes())
        assert manifest["source"] == name
        assert [track["id"] for track in manifest["tracks"]] == ids


def test_index_uses_info_and_rejects_external_files(tmp_path):
    folder = _raw(tmp_path / "rawchart" / "example")
    manifest = index_collection(folder.parent)
    assert json.loads(manifest.read_bytes())["tracks"][0]["audio"] == "song/music.wav"
    with pytest.raises(FileExistsError):
        index_collection(folder.parent)
    (folder / "info.txt").write_text("Song: ../external.wav\nChart: chart.json\nPicture: cover.png")
    with pytest.raises(ValueError, match="inside"):
        index_collection(folder.parent, replace=True)


def test_both_pgr_versions_enter_one_corpus_as_static_v3(tmp_path):
    root = tmp_path / "rawchart" / "phigros"
    for version in (1, 3):
        folder = _raw(root, f"song-{version}")
        move = {"startTime": 0, "endTime": 64}
        if version == 1:
            move.update(start=440260, end=440260)
        else:
            move.update(start=0.5, end=0.5, start2=0.5, end2=0.5)
        line = {
            "bpm": 120,
            "judgeLineMoveEvents": [move],
            "notesAbove": [{"type": 1, "time": 16, "positionX": -3.75}],
        }
        chart = {"formatVersion": version, "offset": 0, "judgeLineList": [line]}
        (folder / "chart.json").write_text(json.dumps(chart))

    projected = tmp_path / "processed" / "phigros_4k_v1"
    corpus = tmp_path / "corpora" / "4k_v1"
    project_4k([index_collection(root)], projected)
    build_corpus([projected], corpus)
    tracks = open_index(corpus).tracks
    assert {t.id for t in tracks} == {"song-1", "song-3"}
    assert all(json.loads(t.chart.read_bytes())["formatVersion"] == 3 for t in tracks)
    assert read_chart(tracks[0]) == read_chart(tracks[1])


def test_augment_only_train_and_no_raw_writes(tmp_path):
    raw = generate_synthetic(tmp_path / "rawchart" / "example")
    originals = {p: file_hash(p) for p in raw.parent.iterdir()}
    data = tmp_path / "ds"
    projected = tmp_path / "projected"
    project_4k([raw], projected)
    build_corpus([projected], data)
    aug = augment(data, tmp_path / "aug", 1.25)
    entries = json.loads(aug.read_bytes())["tracks"]
    assert len(entries) == 3 and all(r["split"] == "train" for r in entries)
    build_corpus([projected, aug], tmp_path / "merged", splits=data)
    combined = open_index(tmp_path / "merged")
    assert len(combined.tracks) == 8
    first, derived = combined.tracks[0], combined.tracks[5]
    assert first.recording == derived.recording
    assert read_chart(derived).events[0].time == pytest.approx(
        read_chart(first).events[0].time / 1.25
    )
    with pytest.raises(ValueError):
        project_4k([raw], raw.parent / "leak")
    with pytest.raises(ValueError):
        generate_synthetic(tmp_path / "datasets" / "rawchart" / "phigros" / "leak")
    assert originals == {p: file_hash(p) for p in raw.parent.iterdir()}


def test_conflict_audit_and_freex_share_the_source(tmp_path):
    folder = _raw(tmp_path / "rawchart" / "example")
    p = folder / "chart.json"
    d = json.loads(p.read_bytes())
    d["judgeLineList"][0]["notesAbove"] = [dict(type=1, time=8, positionX=0.11)] * 3
    p.write_text(json.dumps(d))
    raw = index_collection(folder.parent)
    root = tmp_path / "standard"
    summary = project_4k([raw], root)
    assert summary["removed"] == 1
    report = json.loads((root / "projection/conflicts.jsonl").read_bytes())
    assert report["removed"] == [2] and report["kept"] == [0, 1]
    assert report["source_id"] == "song" and (root / report["projection"]).exists()
    assert project_freex([raw], tmp_path / "free")["notes"] == 3
    free = json.loads((tmp_path / "free/charts/000000.json").read_bytes())
    assert free["notes"][0]["x"] == pytest.approx(0.5 + 0.11 * 9 / 160)
