"""An experiment owns the run directory, reproducibility checks and scheduling."""

import fcntl
import json
import platform
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch

from audiolab.config import Recipe
from audiolab.model import build_model
from audiolab.model.tokenizer import EventTokenizer
from audiolab.runtime.device import device_for
from audiolab.runtime.seed import capture_rng, restore_rng, seed_all
from audiolab.training.data.loader import build_loader
from audiolab.training.engine import optimizer_for, run_epoch
from audiolab.utils.datasets import load_vocabulary, open_index, vocabulary_for
from audiolab.utils.files import digest, ensure_space, write_json

from . import checkpoints
from .lineage import check_split, training_index
from .registry import Registry, now


@contextmanager
def _claim(reg, run, resume):
    folder = reg.folder(run)
    if len(run.encode()) > 100:
        raise ValueError("Experiment name exceeds 100 bytes")
    locks = reg.home / "locks"
    locks.mkdir(exist_ok=True)
    with (locks / f"{run}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if folder.is_symlink():
            raise ValueError("Run directory cannot be a symlink")
        if resume and not (folder / "resume.pt").is_file():
            raise ValueError("Missing resume state")
        if not resume and folder.exists():
            raise FileExistsError(folder)
        ensure_space(reg.home)
        yield folder


def _resume(folder, plan, model, optimizer, device):
    saved = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    previous = saved["plan"]
    old = previous["recipe"]["train"]
    budget = plan["recipe"]["train"]["epochs"]
    if saved["run"] != folder.name or budget < old["epochs"]:
        raise ValueError("Wrong run or reduced epoch budget")
    old["epochs"] = budget
    plan["parent"] = previous["parent"]
    if (
        previous != plan
        or digest(json.loads((folder / "corpus.json").read_bytes())) != plan["lineage"]
    ):
        raise ValueError(
            "Cannot resume after changing data, vocabulary, implementation, or configuration"
        )
    if len(saved["history"]) >= budget:
        raise ValueError("Already completed this training budget")
    model.load_state_dict(saved["weights"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    restore_rng(saved["rng"], device)
    return saved["history"], saved["started"]


def train(
    reg: Registry,
    manifest: Path,
    run: str,
    recipe: Recipe,
    device="cpu",
    *,
    vocabulary=None,
    encoder_from=None,
    init_from=None,
    resume=False,
    progress=None,
):
    if sum(bool(x) for x in (encoder_from, init_from, resume)) > 1:
        raise ValueError("Select one initialization mode")
    with _claim(reg, run, resume) as folder:
        return _execute(
            reg,
            folder,
            Path(manifest),
            recipe,
            device_for(device),
            vocabulary,
            encoder_from,
            init_from,
            resume,
            progress,
        )


def _execute(
    reg, folder, manifest, recipe, device, vocabulary, encoder_from, init_from, resume, progress
):
    stage = recipe.loss.stage
    if stage == "ar":
        from audiolab.training import e2e_ar as task
    else:
        from audiolab.training import two_stage as task

        if vocabulary is not None:
            raise ValueError("Two-stage training does not use an event vocabulary")
    if stage == "arranger" and not (resume or init_from):
        raise ValueError("Initialize the frozen planner using --init-from")
    corpus = open_index(manifest)
    if not corpus.subset("train"):
        raise ValueError("No training recordings")
    if stage != "arranger" and any(t.onsets is not None for t in corpus.tracks):
        raise ValueError("Out-of-fold cues are only for the arranger")
    vocab = None
    if stage == "ar":
        if vocabulary is None:
            vocabulary = vocabulary_for(manifest)
        vocab = load_vocabulary(vocabulary, corpus)
    seed_all(recipe.train.seed)
    tokenizer = EventTokenizer(vocab) if vocab else None
    train_loader = build_loader(corpus, recipe, "train", tokenizer=tokenizer)
    validate = recipe.train.validate_every
    val_loader = (
        build_loader(corpus, recipe, "val", tokenizer=tokenizer)
        if validate and corpus.subset("val")
        else None
    )
    model = build_model(recipe.model, vocab)
    parent = None
    if init_from or encoder_from:
        base = reg.get(init_from or encoder_from)
        check_split(reg, base["id"], [t for t in corpus.tracks if t.split != "train"])
        checkpoints.initialize_from(
            reg, model, recipe, vocab, base["id"], encoder_only=bool(encoder_from)
        )
        parent = dict(id=base["id"], sha256=base["sha256"], encoder_only=bool(encoder_from))
    if stage == "ar" and not resume:
        task.fit_difficulty(model, corpus.subset("train"))
    task.configure(model, recipe.loss, recipe.train.freeze_encoder)
    model.to(device)
    optimizer = optimizer_for(model, recipe.train)
    objective = partial(task.loss, config=recipe.loss)
    lineage = training_index(corpus)
    plan = dict(
        recipe=recipe.as_dict(),
        dataset=corpus.fingerprint,
        lineage=digest(lineage),
        vocabulary=vocab.fingerprint if vocab else None,
        source=checkpoints.source_digest(),
        device=str(device),
        python=platform.python_version(),
        torch=str(torch.__version__),
        parent=parent,
    )
    history = []
    started = now()
    if resume:
        history, started = _resume(folder, plan, model, optimizer, device)
    else:
        folder.mkdir(parents=True)
        write_json(folder / "corpus.json", lineage)

    def save():
        checkpoints.save_state(
            folder / "resume.pt",
            dict(
                run=folder.name,
                started=started,
                history=history,
                plan=plan,
                weights=model.state_dict(),
                optimizer=optimizer.state_dict(),
                rng=capture_rng(device),
            ),
        )

    status = dict(
        run=folder.name,
        status="running",
        started=started,
        plan=plan,
        history=history,
        stage=stage,
        route=recipe.model.route,
        encoder=recipe.model.encoder,
    )
    status_file = folder / "status.json"
    write_json(status_file, status)
    try:
        if not resume:
            save()
        settings = recipe.train
        for epoch in range(len(history) + 1, settings.epochs + 1):
            ensure_space(folder)
            row = run_epoch(
                model,
                train_loader,
                objective,
                device=device,
                epoch=epoch,
                optimizer=optimizer,
                clip_grad=settings.clip_grad,
            )
            row["epoch"] = epoch
            row["steps"] = (history[-1]["steps"] if history else 0) + row["updates"]
            final = epoch == settings.epochs
            if val_loader is not None and (epoch % validate == 0 or final):
                row["validation"] = run_epoch(
                    model, val_loader, objective, device=device, epoch=epoch
                )
            do_eval = (
                settings.benchmark_every
                and corpus.subset("val")
                and (epoch % settings.benchmark_every == 0 or final)
            )
            if final or epoch % settings.save_every == 0 or do_eval:
                row["model_id"] = checkpoints.snapshot(reg, folder.name, model, vocab, plan, row)
            if do_eval:
                from .benchmark import benchmark

                # Initializing a separate prediction model must not change dropout on the next step.
                with torch.random.fork_rng(devices=[]):
                    report = benchmark(reg, manifest, row["model_id"], device)
                row["free"] = dict(macro=report["macro"], errors=len(report["errors"]))
            history.append(row)
            save()
            write_json(status_file, status)
            if progress:
                progress(row)
        status["status"] = "completed"
        return status
    except BaseException as exc:
        status.update(status="interrupted", error=str(exc))
        raise
    finally:
        status["ended"] = now()
        write_json(status_file, status)
