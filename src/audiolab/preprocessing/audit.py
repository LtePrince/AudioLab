"""Store decisions independently of the playable chart and its manifest."""

import json
from collections import Counter
from pathlib import Path
from typing import TextIO

from audiolab.types.charts import ProjectionResult
from audiolab.utils.files import file_hash, write_json


def write_decisions(
    root: Path,
    name: str,
    row: dict,
    result: ProjectionResult,
    conflict_log: TextIO,
) -> dict:
    """Keep one readable decision file per track and one JSONL record per conflict."""
    relative = Path("projection") / name
    origin = {
        "id": row["id"],
        "source": row["source"],
        "source_id": row["source_id"],
        "source_hash": row["source_hash"],
    }
    details = {**origin, "decisions": result.decisions}
    write_json(root / relative, details, indent=2)

    for conflict in result.conflicts:
        entry = {**origin, "projection": relative.as_posix(), **conflict}
        conflict_log.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")

    removed = Counter(item["reason"] for item in result.decisions if not item["keep"])
    return {
        "id": row["id"],
        "input_notes": len(result.decisions),
        "output_notes": len(result.chart.notes),
        "removed": dict(removed),
        "conflict_groups": len(result.conflicts),
        "projection": relative.as_posix(),
        "projection_hash": file_hash(root / relative),
    }


def write_audit(root: Path, summary: dict, reports: list[dict]) -> dict:
    removed = Counter()
    for report in reports:
        removed.update(report["removed"])

    totals = {
        **summary,
        "input_notes": sum(item["input_notes"] for item in reports),
        "output_notes": sum(item["output_notes"] for item in reports),
        "removed": removed.total(),
        "filtered_by": dict(removed),
        "conflict_groups": sum(item["conflict_groups"] for item in reports),
        "affected_tracks": sum(bool(item["removed"]) for item in reports),
    }
    audit = {
        "summary": totals,
        "charts": reports,
        "conflicts_hash": file_hash(root / "projection/conflicts.jsonl"),
    }
    write_json(root / "audit.json", audit, indent=2)

    return totals
