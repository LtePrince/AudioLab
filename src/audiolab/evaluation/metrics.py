"""One-to-one timing and action evaluation, with explicit statistical support."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import pairwise
from math import isfinite
from statistics import fmean

from audiolab.config.evaluation import EvaluationConfig
from audiolab.types.charts import Chart, onset_times, to_notes
from audiolab.utils.charts import match_times

METRICS_VERSION = "4k-events-2"
_DEFAULT = EvaluationConfig()
type Row = dict[str, float | int | None]
_EPS = 1e-12


def _scores(hits: int, ref: int, pred: int):
    return {
        "f1": 2 * hits / (ref + pred) if ref + pred else None,
        "precision": hits / pred if pred else None,
        "recall": hits / ref if ref else None,
    }


def _record(row, name, ms, hits, ref, pred):
    for key, value in _scores(hits, ref, pred).items():
        row[f"{name}_{key}_{ms}"] = value
    row[f"{name}_matches_{ms}"] = hits
    row[f"{name}_reference"] = ref
    row[f"{name}_predicted"] = pred


def evaluate_onsets(reference, prediction, *, config=_DEFAULT, duration=None) -> Row:
    """Inputs are new attack times, excluding pure releases. No chart needed."""
    row: Row = {}
    for ms in (config.strict_ms, config.tolerance_ms):
        pairs = match_times(reference, prediction, ms / 1000)
        _record(row, "onset", ms, len(pairs), len(reference), len(prediction))
    errors = [(prediction[j] - reference[i]) * 1000 for i, j in pairs]
    dense = {
        index
        for k, (a, b) in enumerate(pairwise(reference))
        if b - a <= config.dense_ms / 1000
        for index in (k, k + 1)
    }
    matched = {i for i, _ in pairs}
    row.update(
        onset_ratio=len(prediction) / len(reference) if len(reference) else None,
        reference_onsets=len(reference),
        predicted_onsets=len(prediction),
        matched_onsets=len(pairs),
        matched_mae_ms=fmean(map(abs, errors)) if errors else None,
        matched_bias_ms=fmean(errors) if errors else None,
        dense_onsets=len(dense),
        dense_missed=len(dense - matched),
        unmatched_tail=sum(
            not len(prediction) or t > prediction[-1] + config.tolerance_ms / 1000
            for t in reference
        ),
    )
    if duration is not None:
        if not isfinite(duration) or duration <= 0:
            raise ValueError("Invalid recording duration")
        if any(
            len(times) and (times[0] < 0 or times[-1] > duration + _EPS)
            for times in (reference, prediction)
        ):
            raise ValueError("Onset outside recording")
        start = bisect_left(reference, duration - 10)
        n = len(reference) - start
        row["tail_10s_recall"] = sum(i >= start for i in matched) / n if n else None
        missed = [t for i, t in enumerate(reference) if i not in matched]
        row["gaps_over10s_at_least10ref"] = sum(
            hi - lo > 10 and bisect_right(missed, hi) - bisect_left(missed, lo) >= 10
            for lo, hi in pairwise((0.0, *prediction, duration))
        )
    return row


def _groups(chart: Chart):
    # Full simultaneous event matching includes releases and repeated identical keys.
    groups = defaultdict(lambda: defaultdict(list))
    rests, held, start = [], 0, 0.0
    violations = 0
    for e in chart.events:
        if held == 0:
            rests.append((start, e.time))
        start = e.time
        chord = tuple(sorted((a.lane, a.kind) for a in e.actions))
        groups["event"][chord].append(e.time)
        if all(k == "hold_end" for _, k in chord):
            groups["pure_release"][chord].append(e.time)
        lanes = defaultdict(list)
        for lane, kind in chord:
            lanes[lane].append(kind)
            if kind == "hold_end":
                held -= 1
                groups["hold_end"][lane].append(e.time)
            else:
                if kind == "hold_begin":
                    held += 1
                    groups["hold_start"][lane].append(e.time)
                groups["action"][lane, kind].append(e.time)
                groups["lane"][lane].append(e.time)
                groups["type"][kind].append(e.time)
        for lane, kinds in lanes.items():
            if len(kinds) > 1:
                groups["same_lane"][lane, tuple(kinds)].append(e.time)
            violations += len(kinds) > 2
    if not held:
        rests.append((start, chart.duration))
    return groups, rests, violations


def _match_holds(reference, prediction, tolerance):
    # Within a lane the starts and ends are both sorted (no overlapping holds).
    # If either endpoint is too early, this hold cannot match any later candidate.
    def by_lane(chart):
        lanes = [[] for _ in range(4)]
        for note in to_notes(chart):
            if note.kind == "hold":
                lanes[note.lane].append(note)
        return lanes

    hits = 0
    for a, b in zip(by_lane(reference), by_lane(prediction), strict=True):
        i = j = 0
        while i < len(a) and j < len(b):
            delta = (a[i].time - b[j].time, a[i].end - b[j].end)
            if min(delta) < -tolerance - _EPS:
                i += 1
            elif max(delta) > tolerance + _EPS:
                j += 1
            else:
                hits += 1
                i += 1
                j += 1
    return hits


def evaluate(reference: Chart, prediction: Chart, *, config=_DEFAULT) -> Row:
    if abs(reference.duration - prediction.duration) > 1e-6:
        raise ValueError("Scoring requires equal recording durations")
    ref, pred = onset_times(reference), onset_times(prediction)
    row = evaluate_onsets(ref, pred, config=config, duration=reference.duration)
    actual, rests, ref_overflow = _groups(reference)
    guessed, _, overflow = _groups(prediction)
    for name in (
        "event",
        "action",
        "hold_start",
        "hold_end",
        "pure_release",
        "same_lane",
        "lane",
        "type",
    ):
        a, b = actual[name], guessed[name]
        n, m = sum(map(len, a.values())), sum(map(len, b.values()))
        windows = (
            (config.strict_ms, config.tolerance_ms) if name == "event" else (config.tolerance_ms,)
        )
        for ms in windows:
            matches = sum(len(match_times(a[k], b[k], ms / 1000)) for k in a.keys() & b.keys())
            _record(row, name, ms, matches, n, m)
    ms = config.tolerance_ms
    _record(
        row,
        "hold",
        ms,
        _match_holds(reference, prediction, ms / 1000),
        row["hold_start_reference"],
        row["hold_start_predicted"],
    )
    # Joint F1 counts per-action hits. Keep its distinct event counterpart.
    row[f"joint_f1_{ms}"] = row[f"action_f1_{ms}"]
    row["same_lane_groups"] = row["same_lane_reference"]
    row["overfull_reference_groups"] = ref_overflow
    row["overfull_predicted_groups"] = overflow
    matches = match_times(ref, pred, ms / 1000)
    first, last = [], []
    for i, j in matches:
        delta = 1000 * (pred[j] - ref[i])
        if ref[i] < reference.duration / 3:
            first.append(delta)
        if ref[i] >= reference.duration * 2 / 3:
            last.append(delta)
    row["matched_drift_ms"] = fmean(last) - fmean(first) if first and last else None
    row["drift_observed"] = int(bool(first and last))
    rest = [(lo, hi) for lo, hi in rests if hi - lo >= config.rest_ms / 1000]
    hit = {j for _, j in matches}
    row["rest_insertions"] = sum(
        j not in hit
        for lo, hi in rest
        for j in range(bisect_left(pred, lo), bisect_right(pred, hi))
    )
    return row


def aggregate(rows: dict[str, Row]) -> dict:
    """Macro excludes undefined values. Micro pools counts across the entire set."""
    values = defaultdict(list)
    for row in rows.values():
        for key, value in row.items():
            if value is not None:
                values[key].append(value)
            else:
                values.setdefault(key, [])
    macro = {k: fmean(v) if v else None for k, v in values.items()}
    micro = {}
    for key, counts in values.items():
        group, delimiter, ms = key.rpartition("_matches_")
        if not delimiter:
            continue
        if len(counts) != len(rows):
            raise ValueError("Cannot mix scoring windows or tasks")
        ref = sum(values[f"{group}_reference"])
        pred = sum(values[f"{group}_predicted"])
        for metric, score in _scores(sum(counts), ref, pred).items():
            micro[f"{group}_{metric}_{ms}"] = score
        if group == "action":
            micro[f"joint_f1_{ms}"] = micro[f"action_f1_{ms}"]
    for key in ("matched_mae_ms", "matched_bias_ms"):
        if key in values:
            total = sum(row["matched_onsets"] for row in rows.values())
            micro[key] = (
                sum((r[key] or 0) * r["matched_onsets"] for r in rows.values()) / total
                if total
                else None
            )
    return dict(macro=macro, micro=micro, support={k: len(v) for k, v in values.items()})


def compare_songs(references: dict[str, Chart], predictions: dict[str, Chart], *, config=_DEFAULT):
    if not references or references.keys() != predictions.keys():
        raise ValueError("Need predictions for all and only the selected references")
    rows = {k: evaluate(ref, predictions[k], config=config) for k, ref in references.items()}
    return dict(songs=rows, **aggregate(rows))
