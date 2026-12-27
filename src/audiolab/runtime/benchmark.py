"""Generation and reference scoring have independent identities."""

import json
from dataclasses import asdict

from audiolab.config import DecodeConfig
from audiolab.config.evaluation import EvaluationConfig
from audiolab.evaluation import METRICS_VERSION, aggregate, evaluate, evaluate_onsets
from audiolab.inference import GENERATION_VERSION
from audiolab.types.charts import onset_times
from audiolab.utils.charts import chart_from_dict, chart_to_dict
from audiolab.utils.datasets import open_index, read_chart, verify_audio
from audiolab.utils.files import digest, ensure_space, write_json

from .lineage import check_split
from .predict import Predictor
from .registry import now


def benchmark(
    reg, manifest, model_id, device="cpu", split="val", *, config=None, decode=None, mode="free"
):
    if mode not in {"free", "conditional"}:
        raise ValueError("Invalid evaluation mode")
    corpus = open_index(manifest)
    tracks = corpus.subset(split)
    if not tracks:
        raise ValueError(f"No {split} recordings to evaluate")
    item = reg.get(model_id)
    planner = item["stage"] == "planner"
    if mode == "conditional" and item["stage"] not in {"joint", "arranger"}:
        raise ValueError("Conditional assessment requires a trained arranger")
    if split != "train":
        check_split(reg, model_id, tracks)
    config = config or EvaluationConfig()
    decode = decode or DecodeConfig(**item["config"]["decode"])
    key = dict(
        generation_version=GENERATION_VERSION,
        id=item["id"],
        sha256=item["sha256"],
        dataset=corpus.fingerprint,
        mode=mode,
        decode=asdict(decode),
        split=split,
    )
    root = reg.folder(item["run"]) / "evaluation"
    ensure_space(root)
    store = root / "predictions" / digest(key)
    predictor = None
    rows, errors = {}, {}
    for track in tracks:
        try:
            verify_audio(track)
            ref = read_chart(track)
            cache = store / (digest(track.id) + ".json")
            if cache.is_file():
                content = json.loads(cache.read_bytes())
                if content.pop("checksum") != digest(content) or content["track"] != track.id:
                    raise ValueError("Changed cached prediction")
                output = content["prediction"]
            else:
                if predictor is None:
                    predictor = Predictor(reg, item["id"], device)
                if planner:
                    output = list(predictor.onsets(track.audio, decode))
                else:
                    cues = onset_times(ref) if mode == "conditional" else None
                    output = chart_to_dict(predictor(track.audio, decode, onsets=cues))
                content = dict(track=track.id, prediction=output)
                write_json(cache, dict(**content, checksum=digest(content)))
            rows[track.id] = (
                evaluate_onsets(onset_times(ref), output, config=config, duration=ref.duration)
                if planner
                else evaluate(ref, chart_from_dict(output), config=config)
            )
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
            errors[track.id] = str(exc)
    identity = dict(**key, metrics_version=METRICS_VERSION, evaluation=asdict(config))
    totals = aggregate(rows) if not errors else dict(macro={}, micro={}, support={})
    result = dict(
        **identity,
        created=now(),
        tracks=rows,
        errors=errors,
        expected=len(tracks),
        scored=len(rows),
        **totals,
    )
    name = f"{item['id']}-{split}-{corpus.fingerprint}-{digest(identity)[:16]}.json"
    write_json(root / name, result)
    return result
