"""Map runtime records to browser responses without changing the persisted schema."""

from collections import defaultdict

from audiolab.types.charts import to_notes
from audiolab.utils.files import digest

_METRICS = {
    "f1_25": "onset_f1_25",
    "f1_50": "onset_f1_50",
    "p_50": "onset_precision_50",
    "r_50": "onset_recall_50",
    "joint_f1": "joint_f1_50",
    "lane_f1": "lane_f1_50",
    "type_f1": "type_f1_50",
    "hold_f1": "hold_f1_50",
    "ratio": "onset_ratio",
    "tail_10s_recall": "tail_10s_recall",
    "gaps_over10s_at_least10ref": "gaps_over10s_at_least10ref",
    "event_f1": "event_f1_50",
    "onset_gain_f1_50": "onset_gain_f1_50",
    "type_jsd": "type_jsd",
    "longest_repeat": "longest_repeat",
    "repeat_ge_100": "repeat_ge_100",
    "segment_coverage": "segment_coverage",
    "holds_over_30s": "holds_over_30s",
}


def preview(chart, bpm):
    return dict(
        layout="4k",
        duration=chart.duration,
        bpm=bpm,
        notes=[
            dict(time=n.time, end=n.end if n.end is not None else n.time, lane=n.lane, type=n.kind)
            for n in to_notes(chart)
        ],
    )


def _architecture(record, recipe):
    m = recipe.get("model", {})
    route = record.get("route", m.get("route", ""))
    encoder = record.get("encoder", m.get("encoder", "")).upper()
    stage = record.get("stage", recipe.get("loss", {}).get("stage", ""))
    arch = " · ".join(str(s) for s in (route, encoder, stage if stage != "ar" else None) if s)
    vocab = record.get("vocabulary", record.get("plan", {}).get("vocabulary"))
    audio = recipe.get("audio")
    return {
        "architecture": arch,
        "architecture_key": digest(dict(route=route, stage=stage, model=m, audio=audio)),
        "version": digest(dict(model=m, audio=audio, vocab=vocab))[:10],
    }


def _metrics(item):
    ev = item.get("evaluation")
    return {name: ev.get(k) for name, k in _METRICS.items()} if ev else None


def model_view(item):
    parent = item.get("parent")
    return {
        **item,
        "architecture_id": item.get("architecture"),
        **_architecture(item, item["config"]),
        "fixed_density": 1.0,
        "parent": parent["id"] if parent else None,
        "train_metrics": item.get("metrics"),
        "metrics": _metrics(item),
    }


def lineage(models):
    # Populate only factual run and revision provenance. No imported or inferred histories.
    families = {}
    versions = {}
    experiments = {}
    for m in models:
        family = m["architecture"]
        families[family] = dict(id=family, role=m["route"])
        rev = family + "/" + m["version"]
        conf = m["config"].get("model", {})
        version = versions.setdefault(
            rev,
            dict(
                id=rev,
                family=family,
                version=m["version"],
                title=family,
                status="已训练",
                protocol=f"{m['stage']} · {conf.get('encoder_layers', '?')} 层编码器 · 宽度 {conf.get('dim', '?')}",
                experiments=[],
            ),
        )
        run = m["run"]
        if run not in version["experiments"]:
            version["experiments"].append(run)
        experiments.setdefault(
            run,
            dict(
                id=run,
                title=run,
                kind=m["stage"],
                status="已有权重",
                question=family,
                result="数据集 " + m["dataset"][:12],
                models=[family],
                runs=[
                    dict(
                        id=run,
                        revision=rev,
                        family=family,
                        summary=f"{m['epoch']} 轮 · {m['steps']} 步",
                    )
                ],
            ),
        )
    return dict(
        families=list(families.values()),
        versions=list(versions.values()),
        experiments=list(experiments.values()),
        plans=[],
    )


def run_views(reg, datasets=None):
    datasets = datasets or {}
    validation = defaultdict(dict)
    for item in reg.list():
        if metrics := _metrics(item):
            validation[item["run"]][item["epoch"]] = metrics
    output = []
    for record in reg.runs():
        name = record["run"]
        dataset = datasets.get(record["plan"].get("dataset")) or {}
        recipe = record["plan"]["recipe"]
        scores = validation[name]
        rows = []
        for h in record.get("history", ()):
            metrics = scores.get(h["epoch"], {})
            loss = h["metrics"]["step_loss"]
            rows.append(
                {
                    **h,
                    "loss": loss,
                    "f1_50": metrics.get("f1_50"),
                    "f1_25": metrics.get("f1_25"),
                    "joint_f1": metrics.get("joint_f1"),
                }
            )
        ranking = [
            ((m["f1_25"] + m["f1_50"]) / 2, e)
            for e, m in scores.items()
            if m["f1_25"] is not None and m["f1_50"] is not None
        ]
        score, epoch = max(ranking, default=(None, None))
        last = rows[-1] if rows else {}
        audio = recipe["audio"]
        model = recipe["model"]
        output.append(
            {
                **record,
                **_architecture(record, recipe),
                "dataset_name": dataset.get("name"),
                "projection": dataset.get("projection"),
                "epoch": last.get("epoch", 0),
                "epochs": recipe["train"]["epochs"],
                "history": rows,
                "epoch_seconds": last.get("seconds"),
                "updates": last.get("steps"),
                "started_at": record.get("started"),
                "updated_at": record.get("ended") or record.get("updated") or record.get("started"),
                "best_score": score,
                "best_epoch": epoch,
                "audio_config": dict(
                    win_length=audio["window"],
                    hop_length=audio["hop"],
                    stride=model["stride"],
                    stack=model["stack"],
                ),
                "comparison": [
                    dict(name=f"E{n}", split="val", metrics=m) for n, m in sorted(scores.items())
                ],
            }
        )
    return output
