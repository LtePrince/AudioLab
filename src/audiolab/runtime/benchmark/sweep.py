"""Compare frozen checkpoints. Keep per-song reports on disk and resume via caches."""

from collections import defaultdict
from pathlib import Path
from statistics import median

from audiolab.config.evaluation import EvaluationConfig
from audiolab.evaluation import compare_reports, select_models
from audiolab.evaluation.reporting import write_summary_csv
from audiolab.utils.files import ensure_space, write_json
from audiolab.utils.log import get_logger

from ..registry import now
from .runner import benchmark

log = get_logger(__name__)


def _metrics(report):
    result = dict(report["macro"])
    for condition, row in report["teacher_forcing"].items():
        prefix = "tf_" if condition == "matched" else f"tf_{condition}_"
        result.update({prefix + key: value for key, value in row.items()})
    tracks = list(report["tracks"].values())
    for key in ("unique_words", "longest_repeat"):
        if key in result:
            result["median_" + key] = median(row[key] for row in tracks)
    if len(report["seed_results"]) == 1:
        for key in ("repeat_ge_100", "alternation_ge_100", "holds_over_30s"):
            if key in result:
                result["tracks_with_" + key] = sum(row[key] > 0 for row in tracks)
    return result


def _compact(report):
    """Comparisons need supported observations, never full traces or local windows."""
    omit = {"seed_results", "teacher_tracks", "by_difficulty", "stability"}
    compact = {k: v for k, v in report.items() if k not in omit}
    compact["seed_results"] = {
        seed: {k: row[k] for k in ("tracks", "complete", "scored", "expected", "errors")}
        for seed, row in report["seed_results"].items()
    }
    return compact


def sweep(
    reg,
    manifest,
    model_ids,
    device="cpu",
    *,
    output,
    panels=None,
    config=None,
    mode="free",
    cached_only=False,
    teacher_full_split=False,
    validate=None,
):
    """panels maps a split to the track IDs for generation, or None for a full split."""
    config = config or EvaluationConfig()
    panels = {"val": None} if panels is None else panels
    if not panels or panels.keys() - {"train", "val", "test"}:
        raise ValueError("Expected named evaluation splits")
    if not model_ids or len(set(model_ids)) != len(model_ids):
        raise ValueError("Expected a nonempty list of unique model IDs")
    items = [reg.get(model_id) for model_id in model_ids]
    output = Path(output)
    ensure_space(output)
    summary = dict(
        models=list(model_ids),
        panels=panels,
        profile=config.profile,
        mode=mode,
        evaluation=config.as_dict(),
        results=[],
        errors={},
        completed=False,
    )
    groups = defaultdict(list)

    def save(current):
        summary.update(current=current, updated=now())
        write_summary_csv(output / "summary.csv", summary)
        write_json(output / "summary.json", summary, indent=2)

    for item in items:
        model_id = item["id"]
        save(model_id)
        log.info("Evaluating %s with profile=%s", model_id, config.profile)
        metrics, scored, protocols, pending = {}, {}, {}, {}
        try:
            for split, selection in panels.items():
                report = benchmark(
                    reg,
                    manifest,
                    model_id,
                    device,
                    split,
                    selection=selection,
                    config=config,
                    mode=mode,
                    cached_only=cached_only,
                    teacher_full_split=teacher_full_split,
                )
                if not report["complete"]:
                    raise ValueError(f"Incomplete {split} for {model_id}: {report['errors']}")
                if validate is not None:
                    validate(item, report)
                metrics[split] = _metrics(report)
                scored[split] = report["scored"]
                protocols[split] = report["protocol_id"]
                pending[split] = _compact(report)
        except (ValueError, RuntimeError, OSError, LookupError, TypeError, ArithmeticError) as exc:
            log.exception("Benchmark failed for %s", model_id)
            summary["errors"][model_id] = str(exc)
        else:
            for split, compact in pending.items():
                groups[split].append(compact)
            summary["results"].append(
                dict(
                    id=model_id,
                    epoch=item["epoch"],
                    sha256=item["sha256"],
                    protocols=protocols,
                    scored=scored,
                    metrics=metrics,
                )
            )
        save(model_id)
    if not summary["errors"]:
        try:
            comparisons = {split: compare_reports(reports) for split, reports in groups.items()}
            rankings = {}
            if mode == "free" and "val" in groups and groups["val"][0]["full_split"]:
                rankings = select_models(groups["val"])
            summary.update(comparisons=comparisons, rankings=rankings, completed=True)
        except ValueError as exc:
            summary["errors"]["comparison"] = str(exc)
    save(None)
    return summary
