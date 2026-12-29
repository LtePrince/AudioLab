"""Only compare complete reports from the same protocol and cohort."""

from collections.abc import Iterable

from audiolab.types.evaluation import BenchmarkReport, Row, SeedResult
from audiolab.utils.files import digest


def complete_for(result: SeedResult, rows: dict[str, Row]) -> bool:
    """All and only the requested tracks must have a successful generation."""
    return (
        bool(rows)
        and result.get("complete", True) is True
        and not result.get("errors")
        and result.get("scored", len(rows)) == len(rows)
        and result.get("expected", len(rows)) == len(rows)
        and result.get("tracks", {}).keys() == rows.keys()
    )


def _cohort(report: BenchmarkReport) -> tuple:
    rows = report.get("tracks", {})
    seeds = report.get("seed_results", {})
    if not report.get("complete") or not report.get("macro") or not report.get("protocol_id"):
        raise ValueError("Need complete benchmark reports with a protocol_id")
    if (
        not seeds
        or ("seeds" in report and set(map(str, report["seeds"])) != seeds.keys())
        or ("selection" in report and set(report["selection"]) != rows.keys())
        or not all(complete_for(result, rows) for result in (report, *seeds.values()))
    ):
        raise ValueError("Cannot compare incomplete benchmark reports")
    # Check materialized settings as well as the protocol fingerprint. JSON
    # round trips can turn tuples into lists without changing a setting.
    settings = (
        "protocol_id",
        "dataset",
        "split",
        "full_split",
        "mode",
        "profile",
        "task",
        "metrics_version",
        "generation_version",
        "mismatched_tracks",
        "audio_selection",
        "teacher_selection",
        "target_difficulties",
        "evaluation",
        "decode",
    )
    return (
        digest({key: report.get(key) for key in settings}),
        rows.keys(),
        seeds.keys(),
        report["macro"].keys(),
    )


def compare_reports(reports: Iterable[BenchmarkReport]) -> dict:
    """Transpose per-track macro means by metric, retaining undefined values."""
    items = list(reports)
    if not items:
        return {}
    first = items[0]
    cohort = _cohort(first)
    if any(_cohort(item) != cohort for item in items[1:]):
        raise ValueError("Cannot compare reports across protocols, tasks, seeds or track sets")
    ids = [item["id"] for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate model id in benchmark comparison")
    return {
        **{key: first[key] for key in ("protocol_id", "dataset", "split", "mode")},
        "models": ids,
        "metrics": {
            name: {item["id"]: item["macro"][name] for item in items} for name in first["macro"]
        },
    }
