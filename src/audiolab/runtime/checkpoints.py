"""A published snapshot is portable. A resume file additionally owns optimizer/RNG state."""

from dataclasses import asdict, fields
from pathlib import Path

import torch

from audiolab.config import EncoderConfig, Recipe
from audiolab.model import build_model
from audiolab.utils.datasets import vocabulary_from_dict, vocabulary_to_dict
from audiolab.utils.files import atomic_file, digest, ensure_space, file_hash

FORMAT = "audiolab.weights/2"


def source_digest():
    root = Path(__file__).resolve().parents[1]
    parts = (
        "training",
        "model",
        "types",
        "config",
        "inference",
        "utils",
    )
    # Scoring changes have a separate protocol version and never affect optimizer state.
    files = [
        p
        for part in parts
        for p in (root / part).rglob("*.py")
        if "evaluation" not in p.relative_to(root).with_suffix("").parts
    ]
    runtime_modules = ("experiments", "checkpoints", "lineage", "device", "seed")
    files += [root / "runtime" / f"{name}.py" for name in runtime_modules]
    return digest({p.relative_to(root).as_posix(): file_hash(p) for p in files})


def save_state(path, state, *, exclusive=False):
    size = sum(x.nbytes for x in state["weights"].values())
    ensure_space(path.parent, size * (1 if exclusive else 4) + 2**20)
    with atomic_file(path, exclusive=exclusive) as stream:
        torch.save(state, stream)


def snapshot(reg, run, model, vocab, plan, row):
    model_id = f"{run}--e{row['epoch']:06d}"
    path = reg.path(model_id)
    cfg = plan["recipe"]
    meta = dict(
        format=FORMAT,
        id=model_id,
        run=run,
        epoch=row["epoch"],
        plan=plan,
        vocabulary=vocabulary_to_dict(vocab) if vocab else None,
    )
    weights = model.state_dict()
    if path.exists():
        # Recovery after a crash between committing the file and committing the index.
        saved = torch.load(path, map_location="cpu", weights_only=True)
        previous = saved.pop("weights")
        if (
            saved != meta
            or previous.keys() != weights.keys()
            or any(not torch.equal(previous[key], value.cpu()) for key, value in weights.items())
        ):
            raise ValueError(f"Checkpoint identity already used: {model_id}")
        try:
            existing = reg.get(model_id)
        except LookupError:
            pass
        else:
            if existing["sha256"] != file_hash(path):
                raise ValueError("Modified checkpoint")
            return model_id
    else:
        save_state(path, {**meta, "weights": weights}, exclusive=True)
    summary = dict(
        route=cfg["model"]["route"],
        encoder=cfg["model"]["encoder"],
        stage=cfg["loss"]["stage"],
        config=cfg,
        steps=row["steps"],
        metrics=row["metrics"],
        validation=row.get("validation"),
        dataset=plan["dataset"],
        vocabulary=plan["vocabulary"],
        lineage=plan["lineage"],
        parent=plan["parent"],
        architecture=digest(
            {"model": cfg["model"], "audio": cfg["audio"], "vocab": plan["vocabulary"]}
        ),
    )
    reg.add(model_id, run, row["epoch"], file_hash(path), summary)
    return model_id


def read_snapshot(reg, model_id):
    item = reg.get(model_id)
    path = reg.path(item["id"])
    if not item["available"] or file_hash(path) != item["sha256"]:
        raise ValueError("Invalid checkpoint file")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state.get("format") != FORMAT
        or any(state[k] != item[k] for k in ("id", "run", "epoch"))
        or state["plan"]["recipe"] != item["config"]
        or state["plan"]["vocabulary"] != item["vocabulary"]
    ):
        raise ValueError("Checkpoint metadata does not match registry")
    return state


def restore_file(path, device, *, expected_hash=None):
    sha = file_hash(path)
    if expected_hash is not None and sha != expected_hash:
        raise ValueError("Checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model, recipe, vocab = _load(state, device)
    item = dict(id=state["id"], sha256=sha, stage=recipe.loss.stage)
    return item, model, recipe, vocab


def _load(state, device):
    if state.get("format") != FORMAT:
        raise ValueError("Unsupported snapshot format")
    recipe = Recipe.from_dict(state["plan"]["recipe"])
    vocab = vocabulary_from_dict(state["vocabulary"]) if state.get("vocabulary") else None
    if (vocab.fingerprint if vocab else None) != state["plan"]["vocabulary"]:
        raise ValueError("Snapshot vocabulary changed")
    # Bind stored tensors directly. Concurrent loads must not advance the training RNG.
    with torch.device("meta"):
        model = build_model(recipe.model, vocab)
    model.load_state_dict(state["weights"], strict=True, assign=True)
    return model.to(device).eval(), recipe, vocab


def restore(reg, model_id, device):
    return _load(read_snapshot(reg, model_id), device)


def initialize_from(reg, model, recipe, vocab, parent_id, *, encoder_only):
    state = read_snapshot(reg, parent_id)
    old = Recipe.from_dict(state["plan"]["recipe"])
    if old.audio != recipe.audio:
        raise ValueError("Parent uses different feature settings")
    if encoder_only:
        keys = {field.name for field in fields(EncoderConfig)}
        if any(asdict(old.model)[k] != asdict(recipe.model)[k] for k in keys):
            raise ValueError("Parent encoder configuration differs")
        module = model.encoder
        weights = {
            k.removeprefix("encoder."): v
            for k, v in state["weights"].items()
            if k.startswith("encoder.")
        }
    else:
        if (
            old.model != recipe.model
            or (vocab.fingerprint if vocab else None) != state["plan"]["vocabulary"]
        ):
            raise ValueError("Parent model or ordered event vocabulary differs")
        module = model
        weights = state["weights"]
    module.load_state_dict(weights, strict=True)
