"""Record which recordings trained a checkpoint, including transfer parents."""

import json

from audiolab.utils.files import digest


def training_index(corpus):
    return dict(
        dataset=corpus.fingerprint,
        training=corpus.training_fingerprint,
        projection=corpus.projection_fingerprint,
        tracks=[
            dict(id=t.id, recording=t.recording, audio_hash=t.audio_hash, split=t.split)
            for t in corpus.tracks
        ],
    )


def check_split(reg, model_id, held_out):
    seen = set()
    hashes = {t.audio_hash for t in held_out}
    groups = {t.recording for t in held_out}
    while model_id:
        item = reg.get(model_id)
        if item["id"] in seen:
            raise ValueError("Cycle in parent runs")
        seen.add(item["id"])
        log = json.loads((reg.folder(item["run"]) / "corpus.json").read_bytes())
        if digest(log) != item["lineage"] or log["dataset"] != item["dataset"]:
            raise ValueError("Experiment recording index changed")
        for row in log["tracks"]:
            if row["split"] == "train" and (
                row["recording"] in groups or row["audio_hash"] in hashes
            ):
                raise ValueError(f"Data leakage from {model_id}: {row['id']}")
        parent = item.get("parent")
        model_id = parent["id"] if parent else None
        if parent and reg.get(model_id)["sha256"] != parent["sha256"]:
            raise ValueError("Parent identity mismatch")
