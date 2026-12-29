"""Wide CSV tables with shared metric columns and explicit sample scopes."""

import csv
from io import TextIOWrapper
from pathlib import Path

from audiolab.types.evaluation import BenchmarkReport
from audiolab.utils.files import atomic_file

_IDENTITY = ("id", "protocol_id", "dataset", "split", "mode", "profile", "complete")
_INDEX = ("scope", "condition", "seed", "difficulty", "track", "count", "error")


def _rows(report: BenchmarkReport):
    difficulties = report.get("difficulties", {})
    for seed, result in [("", report), *report.get("seed_results", {}).items()]:
        for key in ("macro", "micro", "support"):
            if result.get(key):
                yield dict(scope=key, seed=seed, count=result.get("scored")), result[key]
        for track, row in result["tracks"].items():
            yield (
                dict(scope="track", seed=seed, track=track, difficulty=difficulties.get(track)),
                row,
            )
        for track, error in result.get("errors", {}).items():
            yield dict(scope="error", seed=seed, track=track, error=error), {}
    for band, result in report.get("by_difficulty", {}).items():
        for key in ("macro", "micro", "support"):
            yield dict(scope=key, difficulty=band, count=result["count"]), result[key]
    for condition, row in report.get("teacher_forcing", {}).items():
        yield dict(scope="teacher_forcing", condition=condition, count=row.get("examples")), row
    stability = report.get("stability", {})
    if stability:
        for stat in ("mean", "std", "min", "max"):
            yield (
                dict(scope=f"seed_{stat}"),
                {name: values[stat] for name, values in stability.items()},
            )
        for name, values in stability.items():
            if worst := values["worst"]:
                track = worst["track"]
                yield (
                    dict(
                        scope="worst",
                        seed=worst["seed"],
                        track=track,
                        difficulty=difficulties.get(track),
                    ),
                    {name: worst["value"]},
                )


def _cell(value):
    # Track names and failure messages can come from untrusted input files.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_csv(path: Path, report: BenchmarkReport) -> None:
    """Use a UTF-8 BOM for spreadsheets. Blank metrics mean no support."""
    rows = list(_rows(report))
    metrics = sorted({name for _, row in rows for name in row})
    identity = [_cell(report.get(key)) for key in _IDENTITY]
    targets = report.get("target_difficulties")
    columns = (*_INDEX, "target_difficulty") if targets is not None else _INDEX
    with atomic_file(path) as stream:
        text = TextIOWrapper(stream, encoding="utf-8-sig", newline="")
        try:
            writer = csv.writer(text)
            writer.writerow([*_IDENTITY, *columns, *metrics])
            for index, row in rows:
                if targets is not None:
                    index["target_difficulty"] = targets.get(index.get("track"))
                writer.writerow(
                    [
                        *identity,
                        *(_cell(index.get(key)) for key in columns),
                        *(row.get(k) for k in metrics),
                    ]
                )
        finally:
            text.detach()


def write_summary_csv(path: Path, summary: dict) -> None:
    """One row per checkpoint and split, including failures during the sweep."""
    rows = []
    for item in summary["results"]:
        for split, metrics in item["metrics"].items():
            rows.append(
                dict(
                    id=item["id"],
                    epoch=item["epoch"],
                    split=split,
                    free_tracks=item["scored"][split],
                    **metrics,
                )
            )
    for model, error in summary["errors"].items():
        rows.append(dict(id=model, error=error))
    fields = ["id", "epoch", "split", "free_tracks", "error"]
    fields.extend(sorted({key for row in rows for key in row} - set(fields)))
    with atomic_file(path) as stream:
        text = TextIOWrapper(stream, encoding="utf-8-sig", newline="")
        try:
            writer = csv.DictWriter(text, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: _cell(v) for k, v in row.items()})
        finally:
            text.detach()
