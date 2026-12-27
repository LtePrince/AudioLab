"""Track-balanced summaries and count-weighted pooled event metrics."""

from collections import defaultdict
from collections.abc import Collection
from math import floor
from statistics import fmean, pstdev

from audiolab.types.evaluation import Row, SeedResult
from audiolab.utils.evaluation import scores

from .comparison import complete_for
from .selection import higher_is_better


def _columns(rows: Collection[Row]) -> dict[str, list[float]]:
    columns = defaultdict(list)
    for row in rows:
        for name, value in row.items():
            column = columns[name]
            if value is not None:
                column.append(value)
    return columns


def _means(columns: dict[str, list[float]]) -> Row:
    return {key: fmean(values) if values else None for key, values in columns.items()}


def _micro(rows: Collection[Row], columns: dict[str, list[float]]) -> Row:
    micro = {}
    for key, counts in columns.items():
        group, delimiter, ms = key.rpartition("_matches_")
        if not delimiter:
            continue
        ref = columns.get(f"{group}_reference", [])
        pred = columns.get(f"{group}_predicted", [])
        if not len(counts) == len(ref) == len(pred) == len(rows):
            raise ValueError("Cannot mix scoring windows or tasks")
        for metric, score in scores(sum(counts), sum(ref), sum(pred)).items():
            micro[f"{group}_{metric}_{ms}"] = score
        if group == "action":
            micro[f"joint_f1_{ms}"] = micro[f"action_f1_{ms}"]
    for key in ("matched_mae_ms", "matched_bias_ms"):
        if key in columns:
            total = sum(row["matched_onsets"] for row in rows)
            micro[key] = (
                sum((row[key] or 0) * row["matched_onsets"] for row in rows) / total
                if total
                else None
            )
    return micro


def _summarize(rows: dict[str, Row], seed_results: dict[str, SeedResult] | None = None) -> dict:
    columns = _columns(rows.values())
    if seed_results and len(seed_results) > 1:
        # Pool original observations. Multiplying a mean error by a mean hit
        # count loses the correlation between these quantities across seeds.
        raw = [seed["tracks"][track] for seed in seed_results.values() for track in rows]
        micro = _micro(raw, _columns(raw))
    else:
        micro = _micro(rows.values(), columns)
    return {
        "macro": _means(columns),
        "micro": micro,
        "support": {key: len(values) for key, values in columns.items()},
    }


def aggregate(rows: dict[str, Row]) -> dict:
    """Macro and support count tracks. Micro pools event counts."""
    return _summarize(rows)


def by_difficulty(
    rows: dict[str, Row],
    difficulties: dict[str, float | None],
    *,
    seed_results: dict[str, SeedResult] | None = None,
) -> dict[str, dict]:
    """Group tracks by integer difficulty band [n, n+1), retaining unknowns."""
    if seed_results is not None and (
        not seed_results or not all(complete_for(result, rows) for result in seed_results.values())
    ):
        return {}
    groups = defaultdict(dict)
    for track, row in rows.items():
        difficulty = difficulties.get(track)
        key = "unknown" if difficulty is None else str(floor(difficulty))
        groups[key][track] = row
    return {
        key: {"count": len(group), **_summarize(group, seed_results)}
        for key, group in groups.items()
    }


def _stability(seed_results: dict[str, SeedResult]) -> dict[str, dict]:
    """Describe seed macro variation and the worst individual generation."""
    macros = [_means(_columns(result["tracks"].values())) for result in seed_results.values()]
    stats = {}
    for name, values in _columns(macros).items():
        high = higher_is_better(name)
        worst = None
        if values and high is not None:
            samples = (
                (row[name], seed, track)
                for seed, result in seed_results.items()
                for track, row in result["tracks"].items()
                if row.get(name) is not None
            )
            value, seed, track = (min if high else max)(samples)
            worst = {"seed": seed, "track": track, "value": value}
        stats[name] = {
            "mean": fmean(values) if values else None,
            "std": pstdev(values) if values else None,
            "min": min(values, default=None),
            "max": max(values, default=None),
            "worst": worst,
        }
    return stats


def combine_seeds(seed_results: dict[str, SeedResult]) -> dict:
    """Average each track first. A missing generation invalidates all totals."""
    if not seed_results:
        raise ValueError("At least one seed is required")
    results = list(seed_results.values())
    first = results[0]["tracks"]
    tracks = {
        track: (
            row
            if len(results) == 1
            else _means(_columns([result["tracks"][track] for result in results]))
        )
        for track, row in first.items()
        if all(track in result["tracks"] for result in results)
    }
    if not all(complete_for(result, tracks) for result in results):
        return dict(tracks=tracks, macro={}, micro={}, support={}, stability={})
    return dict(
        tracks=tracks, **_summarize(tracks, seed_results), stability=_stability(seed_results)
    )
