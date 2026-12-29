"""Local Workbench round trips without external services or real datasets."""

import asyncio
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep

import httpx
import numpy as np
import pytest
import soundfile as sf
import torch
import yaml
from PIL import Image

from audiolab.api.app import create_app
from audiolab.api.catalog import Catalog
from audiolab.api.presentation import model_view
from audiolab.api.training import _dataset_metadata
from audiolab.cli.main import main
from audiolab.config import Recipe
from audiolab.config.evaluation import EvaluationConfig
from audiolab.evaluation import METRICS_VERSION
from audiolab.inference import GENERATION_VERSION
from audiolab.model import build_model
from audiolab.preprocessing import index_collection
from audiolab.runtime import benchmark, checkpoints, experiments
from audiolab.runtime.exports import export_result, pack_phira
from audiolab.runtime.jobs import Jobs
from audiolab.runtime.lineage import training_index
from audiolab.runtime.predict import Predictor
from audiolab.runtime.registry import Registry, now
from audiolab.runtime.storage.db import connect
from audiolab.types.charts import Note, from_notes
from audiolab.utils.charts import decode_pgr_v3, encode_pgr_v3
from audiolab.utils.datasets import load_vocabulary, open_index
from audiolab.utils.files import digest, file_hash, write_json

CONFIGS = Path(__file__).parents[1] / "configs"
REFERENCE = from_notes([Note(0.1, 0, "hold", 0.8), Note(0.1, 1, "tap"), Note(0.75, 0, "drag")], 1)


@pytest.fixture
def audio(tmp_path):
    root = tmp_path / "data/rawchart/phigros"
    item = root / "original"
    item.mkdir(parents=True)
    path = item / "audio.wav"
    sf.write(path, np.zeros(16000, dtype=np.float32), 16000)
    Image.new("RGB", (24, 30)).save(item / "cover.png")
    (item / "info.txt").write_text(
        "Name: 小样\nLevel: IN Lv.14.5\nSong: audio.wav\nChart: chart.json\nPicture: cover.png\n",
        encoding="utf-8",
    )
    write_json(item / "chart.json", encode_pgr_v3(REFERENCE, 170))
    index_collection(root)
    return path


@pytest.mark.parametrize("field", ["format", "source"])
def test_catalog_requires_explicit_manifest_identity(tmp_path, audio, field):
    root = audio.parent.parent
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_bytes())
    del data[field]
    write_json(manifest, data)
    with pytest.raises(ValueError, match="audiolab.raw/1" if field == "format" else "source"):
        Catalog(root, tmp_path).get(audio.parent.name)


def test_missing_song_rating_is_not_an_explicit_zero(tmp_path, audio):
    catalog = Catalog(audio.parent.parent, tmp_path)
    item = catalog.get(audio.parent.name)
    write_json(catalog.cache, {catalog._identity(item): {"difficulty": 0}})
    assert catalog.describe(item.key)["has_difficulty"] is True
    no_rating = replace(item, metadata=dict(item.metadata, Level="IN"))
    assert no_rating.describe()["has_difficulty"] is False
    zero = replace(item, metadata=dict(item.metadata, Level="IN Lv.0"))
    assert zero.describe()["has_difficulty"] is True


@pytest.mark.parametrize("field", ["Song", "Chart"])
def test_catalog_and_indexer_require_asset_references(tmp_path, audio, field):
    info = audio.parent / "info.txt"
    lines = info.read_text().splitlines()
    info.write_text("\n".join(line for line in lines if not line.startswith(field + ":")))
    root = audio.parent.parent
    with pytest.raises(ValueError, match=f"missing {field}"):
        Catalog(root, tmp_path).get(audio.parent.name)
    with pytest.raises(ValueError, match=f"missing {field}"):
        index_collection(root, replace=True)


@pytest.fixture
def snapshot(tmp_path):
    reg = Registry(tmp_path / "var")
    recipe = Recipe.load(CONFIGS / "smoke.toml")
    plan = dict(
        recipe=recipe.as_dict(), dataset="synthetic", vocabulary=None, lineage="train", parent=None
    )
    row = dict(epoch=1, steps=2, metrics={"step_loss": 0.9})
    # Exercise the actual loading and inference path with an untrained tiny model.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = build_model(recipe.model, None)
    mid = checkpoints.snapshot(reg, "test", model, None, plan, row)
    write_json(
        reg.folder("test") / "status.json",
        dict(run="test", plan=plan, started=now(), history=[row], status="completed"),
    )
    return reg, mid


@pytest.fixture
def adaln_snapshot(tmp_path, rated_library):
    """A real, untrained checkpoint for testing the public CLI and queued inference."""
    reg = Registry(tmp_path / "var")
    cfg = Recipe.load(CONFIGS / "smoke-ar.toml")
    cfg = replace(
        cfg,
        model=replace(cfg.model, difficulty_embedding="mlp", difficulty_fusion="adaln"),
    )
    ds, vocab_path = rated_library
    corpus = open_index(ds)
    vocab = load_vocabulary(vocab_path, corpus)
    lineage = training_index(corpus)
    write_json(reg.folder("adaln") / "corpus.json", lineage)
    plan = dict(
        recipe=cfg.as_dict(),
        dataset=corpus.fingerprint,
        vocabulary=vocab.fingerprint,
        lineage=digest(lineage),
        parent=None,
    )
    row = dict(epoch=1, steps=2, metrics={})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = build_model(cfg.model, vocab)
    mid = checkpoints.snapshot(reg, "adaln", model, vocab, plan, row)
    return reg, mid


def test_registry_publication_and_identity(snapshot):
    reg, mid = snapshot
    item = reg.get(mid)
    assert item["status"] == "draft"
    with pytest.raises(ValueError):
        reg.add(mid, "test", 1, item["sha256"], {})
    with pytest.raises(ValueError):
        reg.folder("../untrusted")
    with pytest.raises(ValueError):
        reg.change(mid, "default")
    reg.change(mid, "publish")
    reg.change(mid, "default")
    assert Registry(reg.home).get()["id"] == mid
    with pytest.raises(ValueError):
        reg.change(mid, "archive")
    path = reg.path("planner")
    path.write_bytes(b"demo")
    reg.add("planner", "other", 1, file_hash(path), dict(stage="planner"))
    with pytest.raises(ValueError):
        reg.change("planner", "publish")
    reg.path(mid).write_bytes(b"modified")
    with pytest.raises(ValueError):
        reg.change(mid, "publish")


def test_architecture_groups_runs_independently_of_dataset_and_vocabulary(snapshot):
    reg, mid = snapshot
    item = reg.get(mid)
    model = model_view(item)
    assert model["architecture_id"] == item["architecture"]
    assert model["version"] == item["architecture"][:10]
    other = model_view(dict(item, dataset="different", vocabulary="new-vocab"))
    assert other["version"] != model["version"]
    assert other["architecture_key"] == model["architecture_key"]
    config = item["config"]
    for change in [
        dict(route="different"),
        dict(stage="different"),
        dict(config=dict(config, audio=dict(config["audio"], hop=42))),
        dict(config=dict(config, model=dict(config["model"], dim=42))),
    ]:
        assert model_view({**item, **change})["architecture_key"] != model["architecture_key"]


def test_dataset_metadata_cache_and_ambiguity(tmp_path, monkeypatch):
    root = tmp_path / "corpora"
    assert _dataset_metadata(root) == {}
    original = root / "original" / "manifest.json"
    other = root / "other" / "manifest.json"
    projection = {"max_actions_per_lane": 2, "count_releases": False}
    write_json(original, {"fingerprint": "synthetic", "projection": projection})
    write_json(other, {"fingerprint": []})
    initial = {"synthetic": {"name": "original", "projection": projection}}
    assert _dataset_metadata(root) == initial
    with monkeypatch.context() as patch:
        patch.setattr("audiolab.api.training.read_object", lambda path: pytest.fail(str(path)))
        assert _dataset_metadata(root) == initial
    write_json(other, {"fingerprint": "synthetic"})
    assert _dataset_metadata(root) == {"synthetic": None}
    other.write_bytes(b"{broken")
    assert _dataset_metadata(root) == initial
    write_json(original, {"fingerprint": "synthetic"})
    assert _dataset_metadata(root)["synthetic"]["projection"] is None
    original.unlink()
    assert _dataset_metadata(root) == {}


def test_only_show_full_free_val_results(snapshot):
    reg, mid = snapshot
    item = reg.get(mid)
    path = reg.folder("test") / "evaluation" / f"{mid}-val-synthetic-hash.json"
    report = dict(
        id=mid,
        sha256=item["sha256"],
        dataset=item["dataset"],
        split="val",
        mode="free",
        decode=item["config"]["decode"],
        metrics_version=METRICS_VERSION,
        generation_version=GENERATION_VERSION,
        evaluation=EvaluationConfig().as_dict(),
        profile="standard",
        protocol_id="test-protocol",
        complete=True,
        full_split=True,
        selection=["a"],
        seeds=[42],
        seed_results={"42": {"complete": True, "tracks": {"a": {}}}},
        tracks={"a": {}},
        expected=1,
        scored=1,
        macro={"onset_f1_50": 0.25},
        errors={},
        created=now(),
    )
    for changes in [
        dict(mode="conditional"),
        dict(seed_results={}),
        dict(seeds=[42, 43]),
        dict(selection=["other"]),
        dict(full_split=False),
        dict(profile="diagnostic"),
        dict(complete=False),
        dict(sha256="bad"),
        dict(expected=2),
        dict(errors={"a": "error"}),
        dict(decode={}),
    ]:
        write_json(path, {**report, **changes})
        assert not reg.get(mid).get("evaluation")
    write_json(path, report)
    assert reg.get(mid)["evaluation"] == report["macro"]


def test_export_round_trip(tmp_path, audio, snapshot):
    reg, mid = snapshot
    packaged = pack_phira(REFERENCE, audio, title="测试", bpm=193)
    with zipfile.ZipFile(io.BytesIO(packaged)) as archive:
        assert archive.testzip() is None
        info = yaml.safe_load(archive.read("info.yml"))
        assert info["name"] == "测试"
        assert info["format"] == "pgr"
        assert archive.read(info["music"]) == audio.read_bytes()
        assert decode_pgr_v3(json.loads(archive.read(info["chart"])), 1) == REFERENCE
    predictor = Predictor(reg, mid)
    predictor.item["stage"] = "planner"
    with pytest.raises(ValueError):
        export_result(predictor, audio, tmp_path / "refused", package=True)
    with pytest.raises(ValueError, match="difficulty"):
        export_result(predictor, audio, tmp_path / "refused", difficulty=14.7)
    out = tmp_path / "plan"
    result = export_result(predictor, audio, out)
    assert result["onsets"] == len(json.loads((out / "onsets.json").read_bytes()))
    assert not (out / "chart.json").exists()
    with pytest.raises(FileExistsError):
        export_result(predictor, audio, out)


def test_cli_infer_with_target_difficulty(tmp_path, audio, adaln_snapshot):
    reg, mid = adaln_snapshot
    out = tmp_path / "generated"
    args = ["infer", str(audio), "--snapshot", str(reg.path(mid)), "--output", str(out)]
    assert main(args) == 1
    assert not out.exists()
    assert main([*args, "--difficulty", "14.7", "--package"]) == 0
    assert json.loads((out / "metadata.json").read_bytes())["difficulty"] == 14.7
    with zipfile.ZipFile(out / "chart.phira.zip") as archive:
        assert yaml.safe_load(archive.read("info.yml"))["difficulty"] == 14.7


def test_cli_evaluate_with_target_difficulty(rated_library, adaln_snapshot, capsys):
    reg, mid = adaln_snapshot
    ds, _ = rated_library
    args = ["--home", str(reg.home), "evaluate", "--model", mid, "--corpus", str(ds)]
    assert main([*args, "--difficulty", "13.5"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["target_difficulties"] == {"spaced": 13.5}
    assert not reg.get(mid).get("evaluation")


def _run_asgi(coroutine):
    async def run():
        # Drive the ASGI loop even on restricted systems without socket wakeups.
        task = asyncio.create_task(coroutine)
        async with asyncio.timeout(40):
            while not task.done():
                await asyncio.wait([task], timeout=0.005)
            await task

    asyncio.run(run())


async def _poll(client, path):
    for _ in range(400):
        row = (await client.get(path)).json()
        if row["status"] not in {"running", "queued"}:
            assert row["status"] == "completed", row
            return row
        await asyncio.sleep(0.025)
    pytest.fail("Background task did not finish")


async def _exercise(app, audio, mid):
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1/api/v1/"
        ) as c,
    ):
        assert (await c.get("health")).status_code == 200
        for headers in ({"host": "example.org"}, {"origin": "https://example.org"}):
            assert (await c.get("models", headers=headers)).status_code == 403
        assert (await c.get("models/history")).json()["experiments"][0]["id"] == "test"
        run = (await c.get("training")).json()[0]
        assert run["history"][0]["loss"] == 0.9
        assert run["dataset_name"] is None
        assert run["projection"] is None
        assert run["architecture_key"] == (await c.get("models")).json()[0]["architecture_key"]
        assert (
            await c.post("training", json={"run": "../x", "recipe": "smoke"})
        ).status_code == 422
        assert (
            await c.post("training", json={"run": "new", "recipe": "../../x"})
        ).status_code == 422
        task = (await c.post("training", json={"run": "new", "recipe": "smoke"})).json()
        await _poll(c, "training/tasks/" + task["id"])
        task = (
            await c.post(f"models/{mid}/evaluate", json={"split": "val", "mode": "conditional"})
        ).json()
        assessment = await _poll(c, "training/tasks/" + task["id"])
        assert assessment["scored"] == 2
        song = (await c.get("songs")).json()[0]
        assert song["note_count"] == 3 and song["difficulty"] == 14.5 and song["has_difficulty"]
        assert (await c.get("songs/original/cover")).headers["content-type"] == "image/jpeg"
        assert (await c.get("songs/original/illustration")).headers["content-type"] == "image/png"
        preview = (await c.get("songs/original/result")).json()
        assert preview["bpm"] == 170 and len(preview["notes"]) == 3
        assert (
            await c.get("songs/original/audio", headers={"range": "bytes=0-2"})
        ).status_code == 206
        files = {"file": ("audio.wav", audio.read_bytes(), "audio/wav")}
        assert (await c.post("jobs", files=files, data={"model_id": mid})).status_code == 404
        for action in ["publish", "default"]:
            assert (await c.post(f"models/{mid}/{action}")).status_code == 200
        assert len((await c.get("models/releases")).json()) == 2
        assert (await c.post("jobs", files=files, data={"density": "3"})).status_code == 422
        assert (await c.post("jobs", files=files, data={"difficulty": "0"})).status_code == 422
        submit = await c.post("jobs", files=files, data={"bpm": "195"})
        assert submit.status_code == 202
        path = "jobs/" + submit.json()["id"]
        job = await _poll(c, path)
        assert job["difficulty"] is None
        assert job["audio_sha256"] == song["audio_sha256"] and job["model_id"] == mid
        assert len((await c.get(path + "/result")).json()["notes"]) == job["note_count"]
        assert (await c.get(path + "/chart")).json()["judgeLineList"][0]["bpm"] == 195
        assert (await c.head(path + "/audio")).status_code == 200
        package = await c.get(path + "/package")
        with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
            assert archive.testzip() is None
        assert (await c.delete(path)).status_code == 204
        assert (await c.get(path)).status_code == 404


def test_workbench(tmp_path, audio, snapshot, monkeypatch):
    reg, mid = snapshot
    received = []
    monkeypatch.setattr(
        experiments, "train", lambda *args, **kwargs: received.append((args, kwargs))
    )

    def check_benchmark(*args, **kwargs):
        assert args[2] == mid and kwargs["split"] == "val" and kwargs["mode"] == "conditional"
        return dict(macro={}, expected=2, scored=2, errors={})

    monkeypatch.setattr(benchmark, "benchmark", check_benchmark)
    app = create_app(reg.home, datasets=tmp_path / "data", configs=CONFIGS)
    assert "/api/v1/jobs" in app.openapi()["paths"]

    _run_asgi(_exercise(app, audio, mid))
    assert received[0][0][2] == "new"


def test_conditioned_jobs_pin_each_requested_difficulty(
    tmp_path, audio, adaln_snapshot, monkeypatch
):
    reg, mid = adaln_snapshot
    reg.change(mid, "publish")
    reg.change(mid, "default")
    app = create_app(reg.home, datasets=tmp_path / "data")
    observed = []
    predict = Predictor.__call__

    def record(self, path, *, difficulty):
        observed.append(difficulty)
        return predict(self, path, difficulty=difficulty)

    monkeypatch.setattr(Predictor, "__call__", record)

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1/api/v1/"
            ) as client,
        ):
            model = (await client.get(f"models/{mid}")).json()
            assert model["config"]["model"]["difficulty_fusion"] == "adaln"
            files = {"file": ("audio.wav", audio.read_bytes(), "audio/wav")}
            for value in (None, "-1", "nan", "inf", "1e39"):
                data = {} if value is None else {"difficulty": value}
                assert (await client.post("jobs", files=files, data=data)).status_code == 422
            assert (await client.get("jobs")).json() == []
            for value in (0.0, 14.7):
                result = await client.post("jobs", files=files, data={"difficulty": str(value)})
                assert result.status_code == 202, result.text
                assert result.json()["difficulty"] == value
                path = "jobs/" + result.json()["id"]
                job = await _poll(client, path)
                assert job["model_id"] == mid and job["difficulty"] == value
                assert job["density"] == 1.0
                package = await client.get(path + "/package")
                with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
                    assert yaml.safe_load(archive.read("info.yml"))["difficulty"] == value
            assert {j["difficulty"] for j in (await client.get("jobs")).json()} == {0, 14.7}

    _run_asgi(run())
    assert observed == [0, 14.7]


def test_http_evaluate_conditioned_model_on_its_own_corpus(tmp_path, adaln_snapshot, rated_library):
    reg, mid = adaln_snapshot
    ds, _ = rated_library
    ds.rename(ds.with_name("other_corpus"))
    app = create_app(reg.home, datasets=tmp_path, configs=CONFIGS)

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1/api/v1/"
            ) as client,
        ):
            path = f"models/{mid}/evaluate"
            assert (await client.post(path, json={"difficulty": -1})).status_code == 422
            for data, expected in [({}, 11.6), ({"difficulty": 13.7}, 13.7)]:
                result = await client.post(path, json=data)
                assert result.status_code == 202
                row = await _poll(client, "training/tasks/" + result.json()["id"])
                assert row["target_difficulties"] == {"spaced": expected}

    _run_asgi(run())


def test_concurrent_job_migration_preserves_existing_queue(audio, snapshot):
    reg, mid = snapshot
    reg.change(mid, "publish")
    with audio.open("rb") as stream:
        job = Jobs(reg).enqueue(stream, "input.wav", mid)
    with connect(reg.home, write=True) as db:
        db.execute("ALTER TABLE jobs DROP COLUMN difficulty")
    with ThreadPoolExecutor(max_workers=4) as pool:
        registries = list(pool.map(Registry, [reg.home] * 4))
    for registry in registries:
        assert Jobs(registry).get(job["id"]) == job


def test_restart_requeues_pinned_job(audio, snapshot):
    reg, mid = snapshot
    reg.change(mid, "publish")
    jobs = Jobs(reg)
    with audio.open("rb") as stream:
        job = jobs.enqueue(stream, "../../input.wav", mid)
    assert job["filename"] == "input.wav"
    with pytest.raises(ValueError):
        jobs.delete(job["id"])
    reg.change(mid, "archive")
    with connect(reg.home, write=True) as db:
        db.execute("UPDATE jobs SET status='running'")
    with Jobs(reg).worker() as restart:
        with pytest.raises(BlockingIOError), Jobs(reg).worker():
            pass
        deadline = monotonic() + 10
        while restart.get(job["id"])["status"] in ("queued", "running") and monotonic() < deadline:
            sleep(0.02)
    assert jobs.get(job["id"])["status"] == "completed"
    assert jobs.get(job["id"])["model_id"] == mid


def test_http_train_evaluate_publish(tiny_library, tmp_path):
    """Use a real training task on a tiny library instead of stubbing the worker."""
    app = create_app(tmp_path / "serving", datasets=tmp_path, configs=CONFIGS)

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1/api/v1/"
            ) as client,
        ):

            async def submit(path, payload):
                result = await client.post(path, json=payload)
                assert result.status_code == 202, result.text
                return await _poll(client, "training/tasks/" + result.json()["id"])

            await submit("training", {"run": "server-ar", "recipe": "smoke-ar"})
            mid = "server-ar--e000001"
            run = (await client.get("training")).json()[0]
            model = (await client.get(f"models/{mid}")).json()
            assert run["dataset_name"] == tiny_library[0].name
            manifest = json.loads((tiny_library[0] / "manifest.json").read_bytes())
            assert run["projection"] == manifest["projection"]
            assert run["projection"]["max_actions_per_lane"] == 2
            assert run["projection"]["count_releases"] is True
            assert run["plan"]["dataset"] == model["dataset"]
            assert run["architecture_key"] == model["architecture_key"]
            assert run["version"] == model["version"]
            invalid = await client.post(f"models/{mid}/evaluate", json={"difficulty": 15})
            assert invalid.status_code == 422
            report = await submit(f"models/{mid}/evaluate", {"split": "val", "mode": "free"})
            assert report["scored"] == report["expected"] > 0
            for action in ["publish", "default"]:
                assert (await client.post(f"models/{mid}/{action}")).status_code == 200
            assert Registry(tmp_path / "serving").get()["id"] == mid

    _run_asgi(run())
