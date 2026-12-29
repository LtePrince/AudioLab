"""Checkpoint identity is immutable. Only publication policy is editable."""

import json
import re
import sqlite3
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from audiolab.config.evaluation import EvaluationConfig
from audiolab.evaluation import METRICS_VERSION
from audiolab.inference import GENERATION_VERSION
from audiolab.utils.files import encode, file_hash

from .storage.db import connect, identifier, initialize


def now() -> str:
    return datetime.now(UTC).isoformat()


def requires_difficulty(item: dict) -> bool:
    """Read a registered model's input contract without loading its weights."""
    return item["stage"] == "ar" and item["config"]["model"].get("difficulty_fusion") == "adaln"


@lru_cache(maxsize=512)
def _report_summary(path: Path, stamp: tuple[int, int, int]):
    """Retain small summaries across status polls. File replacement changes the cache key."""
    report = json.loads(path.read_bytes())
    if not (
        isinstance(report, dict)
        and report.get("split") == "val"
        and report.get("mode") == "free"
        and report.get("complete") is True
        and report.get("full_split") is True
        and report.get("protocol_id")
        and report.get("seed_results")
        and isinstance(report.get("seed_results"), dict)
        and isinstance(report.get("seeds"), list)
        and set(map(str, report["seeds"])) == report["seed_results"].keys()
        and report.get("metrics_version") == METRICS_VERSION
        and report.get("generation_version") == GENERATION_VERSION
        and report.get("expected") == report.get("scored")
        and isinstance(report.get("tracks"), dict)
        and len(report["tracks"]) == report.get("scored")
        and report["tracks"]
        and isinstance(report.get("selection"), list)
        and all(isinstance(t, str) for t in report["selection"])
        and set(report["selection"]) == report["tracks"].keys()
        and not report.get("errors")
        and all(
            isinstance(seed, dict)
            and seed.get("complete") is True
            and not seed.get("errors")
            and isinstance(seed.get("tracks"), dict)
            and seed["tracks"].keys() == report["tracks"].keys()
            for seed in report["seed_results"].values()
        )
        and isinstance(report.get("macro"), dict)
        and isinstance(report.get("evaluation"), dict)
        and isinstance(report.get("created"), str)
    ):
        return None
    keys = (
        "id",
        "dataset",
        "sha256",
        "macro",
        "decode",
        "created",
        "evaluation",
        "mode",
        "generation_version",
        "metrics_version",
        "profile",
        "protocol_id",
        "seeds",
        "support",
        "teacher_forcing",
    )
    return {k: report.get(k) for k in keys}


class Registry:
    def __init__(self, home: Path):
        self.home = Path(home).resolve()
        initialize(self.home)

    def folder(self, run: str):
        return self.home / "runs" / identifier(run)

    def path(self, model_id: str):
        return self.home / "models" / f"{identifier(model_id)}.pt"

    def add(self, model_id, run, epoch, sha, summary):
        if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError("Invalid checkpoint checksum")
        if type(epoch) is not int or epoch < 0 or not isinstance(summary, dict):
            raise ValueError("Invalid checkpoint metadata")
        path = self.path(model_id)
        if path.is_symlink() or not path.is_file() or file_hash(path) != sha:
            raise ValueError("Checkpoint content must match its registration")
        try:
            with connect(self.home, write=True) as db:
                db.execute(
                    "INSERT INTO models(id,run,epoch,sha256,summary,created) VALUES(?,?,?,?,?,?)",
                    (
                        identifier(model_id),
                        identifier(run),
                        epoch,
                        sha,
                        encode(summary).decode(),
                        now(),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("A checkpoint already exists for this model id or epoch") from exc

    def _read(self, row):
        data = dict(row)
        out = {**json.loads(data.pop("summary")), **data}
        out["is_default"] = bool(row["is_default"])
        path = self.path(row["id"])
        out["available"] = path.is_file() and not path.is_symlink()
        # Never use a teacher-forced or incomplete comparison as a published score.
        reports = self.folder(row["run"]) / "evaluation"
        valid = []
        for report_path in reports.glob(f"{row['id']}-val-{out.get('dataset')}-*.json"):
            if report_path.is_symlink():
                continue
            try:
                st = report_path.stat()
                report = _report_summary(report_path, (st.st_ino, st.st_mtime_ns, st.st_size))
            except (ValueError, OSError):
                continue
            if report and all(report[k] == out.get(k) for k in ("id", "sha256", "dataset")):
                valid.append(report)
        if valid:
            out["evaluations"] = sorted(valid, key=lambda v: v.get("created") or "", reverse=True)
            for report in out["evaluations"]:
                cfg = report.get("evaluation") or {}
                if (
                    report.get("decode") == out.get("config", {}).get("decode")
                    and report["seeds"] == [out["config"]["decode"]["seed"]]
                    and report.get("profile") == "standard"
                    and cfg == EvaluationConfig().as_dict()
                ):
                    out["evaluation"] = report["macro"]
                    break
        return out

    def get(self, model_id=None, *, published=False):
        with connect(self.home) as db:
            if model_id is None:
                row = db.execute("SELECT * FROM models WHERE is_default=1").fetchone()
            else:
                row = db.execute(
                    "SELECT * FROM models WHERE id=?", (identifier(model_id),)
                ).fetchone()
        if not row or (published and row["status"] != "published"):
            raise LookupError("No matching model")
        return self._read(row)

    def list(self):
        with connect(self.home) as db:
            records = db.execute("SELECT * FROM models ORDER BY created DESC").fetchall()
        return [self._read(row) for row in records]

    def change(self, model_id, action):
        if action not in ("publish", "default", "archive"):
            raise ValueError("Unknown publication action")
        with connect(self.home, write=True) as db:
            row = db.execute("SELECT * FROM models WHERE id=?", (identifier(model_id),)).fetchone()
            if not row:
                raise LookupError("Unknown model")
            if action != "archive":
                if json.loads(row["summary"]).get("stage") == "planner":
                    raise ValueError("Only full chart generators can be published")
                path = self.path(model_id)
                if path.is_symlink() or not path.is_file() or file_hash(path) != row["sha256"]:
                    raise ValueError("Checkpoint missing or modified")
            if action == "default":
                if row["status"] != "published":
                    raise ValueError("Publish this model before making it the default")
                db.execute("UPDATE models SET is_default=0 WHERE is_default=1")
                db.execute("UPDATE models SET is_default=1 WHERE id=?", (model_id,))
            else:
                if action == "archive" and row["is_default"]:
                    raise ValueError("Choose another default before archiving this model")
                status = "published" if action == "publish" else "archived"
                db.execute("UPDATE models SET status=? WHERE id=?", (status, model_id))
            db.execute(
                "INSERT INTO releases(model_id,action,at) VALUES(?,?,?)", (model_id, action, now())
            )
        return self.get(model_id)

    def releases(self):
        with connect(self.home) as db:
            return [
                dict(row) for row in db.execute("SELECT * FROM releases ORDER BY sequence DESC")
            ]

    def runs(self):
        paths = (self.home / "runs").glob("*/status.json")
        return [
            dict(
                json.loads(p.read_bytes()),
                updated=datetime.fromtimestamp(p.stat().st_mtime, UTC).isoformat(),
            )
            for p in sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)
            if not (p.is_symlink() or p.parent.is_symlink())
        ]
