"""Explicit local training and benchmark entry points. HTTP cannot select paths."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from stat import S_ISREG
from threading import Lock
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from audiolab.config import Recipe
from audiolab.config.evaluation import EvaluationConfig
from audiolab.runtime.registry import now, requires_difficulty
from audiolab.runtime.storage.db import identifier
from audiolab.utils.datasets import default_corpus, validate_difficulty, vocabulary_for
from audiolab.utils.files import read_object
from audiolab.utils.log import get_logger

from .presentation import run_views

log = get_logger(__name__)


class TrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run: str
    recipe: Literal[
        "two-stage",
        "e2e-ar",
        "two-stage/base",
        "two-stage/planner",
        "two-stage/arranger",
        "two-stage/smoke",
        "e2e-ar/base",
        "e2e-ar/adaln",
        "e2e-ar/smoke",
        "smoke",
        "smoke-ar",
    ]
    encoder_from: str | None = None
    init_from: str | None = None
    resume: bool = False


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    split: Literal["val", "test"] = "val"
    profile: Literal["standard", "diagnostic", "full"] = "standard"
    mode: Literal["free", "conditional"] = "free"
    difficulty: float | None = None


class Operations:
    """Keep only small submission statuses here. Experiment results remain on disk."""

    def __init__(self):
        self.lock = Lock()
        self.status = {}

    @contextmanager
    def worker(self):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="audiolab-training") as pool:
            self.pool = pool
            yield

    def submit(self, kind, name, fn, *args, **options):
        task = uuid4().hex
        entry = dict(id=task, name=name, kind=kind, status="running", started=now())

        def execute():
            try:
                result = fn(*args, **options)
                extra = {"status": "completed"}
                if kind == "evaluate":
                    for key in (
                        "profile",
                        "protocol_id",
                        "teacher_forcing",
                        "support",
                        "stability",
                        "by_difficulty",
                        "target_difficulties",
                    ):
                        if key in result:
                            extra[key] = result[key]
                    extra["macro"] = result["macro"]
                    extra["errors"] = result["errors"]
                    extra["scored"] = result["scored"]
                    extra["expected"] = result["expected"]
                    if result["errors"]:
                        extra["status"] = "failed"
            except Exception as exc:
                log.exception("Background %s failed for %s (task=%s)", kind, name, task)
                extra = {"status": "failed", "error": str(exc)[:500]}
            with self.lock:
                self.status[task] = dict(entry, ended=now(), **extra)

        with self.lock:
            if any(e["status"] == "running" for e in self.status.values()):
                raise HTTPException(409, "Another experiment is running")
            if len(self.status) >= 128:
                self.status.pop(next(iter(self.status)))
            self.status[task] = entry
            self.pool.submit(execute)
        return entry


@lru_cache(maxsize=256)
def _manifest_metadata(path: Path, stamp: tuple[int, ...]) -> tuple[str, dict | None] | None:
    """Cache the corpus identity and projection without retaining the track list."""
    try:
        data = read_object(path)
    except (OSError, ValueError, RecursionError):
        return None
    fingerprint = data.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        return None
    projection = data.get("projection")
    return fingerprint, projection if isinstance(projection, dict) else None


def _dataset_metadata(root: Path) -> dict[str, dict | None]:
    datasets = {}
    for path in root.glob("*/manifest.json"):
        try:
            info = path.stat()
        except OSError:
            continue
        if S_ISREG(info.st_mode):
            stamp = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            if metadata := _manifest_metadata(path, stamp):
                fingerprint, projection = metadata
                datasets[fingerprint] = (
                    None
                    if fingerprint in datasets
                    else dict(name=path.parent.name, projection=projection)
                )
    return datasets


def training_routes(reg, device, datasets: Path, configs: Path, tasks: Operations):
    api = APIRouter()
    corpus = default_corpus(datasets)

    @api.get("/training")
    def history():
        return run_views(reg, _dataset_metadata(corpus.parent))

    @api.post("/training", status_code=202)
    def train_model(request: TrainingRequest):
        from audiolab.runtime.experiments import train

        name = identifier(request.run)
        path = Path(request.recipe + ".toml")
        training_recipe = configs / "training" / path
        recipe = Recipe.load(training_recipe if training_recipe.is_file() else configs / path)
        if sum(map(bool, (request.encoder_from, request.init_from, request.resume))) > 1:
            raise ValueError("Choose only one initialization mode")
        if recipe.loss.stage == "arranger" and not (request.init_from or request.resume):
            raise ValueError("Provide an initial model with a trained planner")
        for parent in (request.encoder_from, request.init_from):
            if parent is not None:
                reg.get(parent)
        if not request.resume and reg.folder(name).exists():
            raise HTTPException(409, "A run with this name already exists")
        if request.resume and not (reg.folder(name) / "resume.pt").is_file():
            raise LookupError("Missing resume state")
        vocab = vocabulary_for(corpus) if recipe.loss.stage == "ar" else None
        return tasks.submit(
            "train",
            name,
            train,
            reg,
            corpus,
            name,
            recipe,
            device,
            vocabulary=vocab,
            resume=request.resume,
            encoder_from=request.encoder_from,
            init_from=request.init_from,
        )

    @api.post("/models/{model_id}/evaluate", status_code=202)
    def evaluate_model(model_id: str, request: EvaluationRequest):
        from audiolab.runtime.benchmark import benchmark

        item = reg.get(model_id)
        if request.mode == "conditional" and item["stage"] not in ("joint", "arranger"):
            raise ValueError("Only arrangers support supplied onset times")
        if request.difficulty is not None:
            validate_difficulty(request.difficulty, required=requires_difficulty(item))
        metadata = _dataset_metadata(corpus.parent).get(item["dataset"])
        evaluation_corpus = corpus.parent / metadata["name"] if metadata else corpus
        return tasks.submit(
            "evaluate",
            model_id,
            benchmark,
            reg,
            evaluation_corpus,
            model_id,
            device,
            split=request.split,
            mode=request.mode,
            difficulty=request.difficulty,
            config=EvaluationConfig.preset(request.profile, configs / "evaluation"),
        )

    @api.get("/training/tasks/{task_id}")
    def task_status(task_id: str):
        with tasks.lock:
            if task_id not in tasks.status:
                raise LookupError("Unknown submission")
            return tasks.status[task_id]

    return api
