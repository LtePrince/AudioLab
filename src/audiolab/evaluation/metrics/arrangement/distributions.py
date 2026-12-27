"""Reference and generated lane, type, pattern and hold-duration distributions."""

from collections import Counter
from itertools import pairwise

from audiolab.types.charts import Chart, to_notes
from audiolab.utils.constants import NOTE_KINDS
from audiolab.utils.evaluation import js_divergence


def _pattern(a, b, c, d):
    """Classify four successive attacks, with chords interrupting single-lane patterns."""
    if None in (a, b, c, d):
        return "chord"
    if a == b == c == d:
        return "repeat"
    if a == c and b == d:
        return "alternate"
    if a < b < c < d or a > b > c > d:
        return "staircase"
    return "other"


def _profile(chart: Chart):
    notes = to_notes(chart)
    holds = tuple(n for n in notes if n.kind == "hold")
    attacks = [
        tuple(a.lane for a in e.actions if a.kind != "hold_end")
        for e in chart.events
        if e.has_attack
    ]
    singles = [lanes[0] if len(lanes) == 1 else None for lanes in attacks]
    histograms = {
        "lane": Counter(str(n.lane) for n in notes),
        "type": Counter(n.kind for n in notes),
        "chord": Counter(str(len(lanes)) for lanes in attacks),
        "transition": Counter(
            f"{a}->{b}" for a, b in pairwise(singles) if a is not None and b is not None
        ),
        "pattern": Counter(_pattern(*singles[i : i + 4]) for i in range(len(singles) - 3)),
    }
    return histograms, holds


def distributions(reference, prediction, row):
    actual, a = _profile(reference)
    guessed, b = _profile(prediction)
    for name in actual:
        row[f"{name}_jsd"] = js_divergence(actual[name], guessed[name])
    for prefix, hist in (("reference_", actual), ("", guessed)):
        count = hist["type"].total()
        for kind in NOTE_KINDS:
            row[f"{prefix}{kind}_ratio"] = hist["type"][kind] / count if count else None
        chords = hist["chord"].total()
        row[f"{prefix}chord_ratio"] = 1 - hist["chord"]["1"] / chords if chords else None
    row["hold_duration_w1_s"] = None
    if a and b:
        from scipy.stats import wasserstein_distance

        row["hold_duration_w1_s"] = float(
            wasserstein_distance([n.end - n.time for n in a], [n.end - n.time for n in b])
        )
    details = {
        side: {name: dict(histogram) for name, histogram in profile.items()}
        for side, profile in (("reference", actual), ("prediction", guessed))
    }
    return details, a, b
