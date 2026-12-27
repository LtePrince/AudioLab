"""One-to-one action/hold matching and the structure of four-lane writing."""

from collections import defaultdict

from audiolab.config.evaluation import EvaluationConfig
from audiolab.types.charts import Chart, Note
from audiolab.types.evaluation import EvaluationSample, MetricResult
from audiolab.utils.charts import match_times
from audiolab.utils.evaluation import record_matches

from .distributions import distributions

_EPS = 1e-12


def _groups(chart: Chart):
    """Match full events including releases, and individual attacks with multiplicity."""
    groups = defaultdict(lambda: defaultdict(list))
    violations = 0
    for e in chart.events:
        groups["event"][e.actions].append(e.time)
        if not e.has_attack:
            groups["pure_release"][e.actions].append(e.time)
        lanes = defaultdict(list)
        for action in e.actions:
            lane, kind = action.lane, action.kind
            lanes[lane].append(kind)
            if kind == "hold_end":
                groups["hold_end"][lane].append(e.time)
            else:
                if kind == "hold_begin":
                    groups["hold_start"][lane].append(e.time)
                groups["action"][lane, kind].append(e.time)
                groups["lane"][lane].append(e.time)
                groups["type"][kind].append(e.time)
        for lane, kinds in lanes.items():
            if len(kinds) > 1:
                groups["same_lane"][lane, tuple(kinds)].append(e.time)
            violations += len(kinds) > 2
    return groups, violations


def _match_holds(reference: tuple[Note, ...], prediction: tuple[Note, ...], tolerance: float):
    # Holds never overlap on one lane. If either endpoint is too early, that hold
    # cannot match a later candidate, since starts and ends are both ordered.
    hits = 0
    for lane in range(4):
        a, b = [[note for note in notes if note.lane == lane] for notes in (reference, prediction)]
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


def compute(sample: EvaluationSample, config: EvaluationConfig) -> MetricResult:
    actual, ref_overflow = _groups(sample.reference)
    guessed, overflow = _groups(sample.prediction)
    row = {}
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
            record_matches(row, name, ms, matches, n, m)

    details, ref_holds, pred_holds = distributions(sample.reference, sample.prediction, row)
    ms = config.tolerance_ms
    hits = _match_holds(ref_holds, pred_holds, ms / 1000)
    record_matches(row, "hold", ms, hits, len(ref_holds), len(pred_holds))
    row[f"joint_f1_{ms}"] = row[f"action_f1_{ms}"]
    row["same_lane_groups"] = row["same_lane_reference"]
    row["overfull_reference_groups"] = ref_overflow
    row["overfull_predicted_groups"] = overflow
    return MetricResult(values=row, details=details)
