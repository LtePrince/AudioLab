"""Independent validation leaderboards with explicit metric directions."""

import re
from collections.abc import Iterable

from audiolab.types.evaluation import BenchmarkReport

from .comparison import compare_reports

_HIGH = re.compile(
    r".+_(?:f1|precision|recall)_\d+|.+_f1_gain|tail_\d+(?:\.\d+)?s_recall|segment_coverage|beat_alignment"
)
_LOW = re.compile(
    r".+_jsd|hold_duration_w1_s|matched_(?:mae|p95)_ms|density_mae|longest_repeat|longest_alternation"
    r"|(?:repeat|alternation)_ge_\d+|window_dominant_word_max"
    r"|(?:ngram_)?repeat_ratio_\d+|dominant_word_ratio|gaps_over\d+(?:\.\d+)?s_at_least10ref|early_eos"
    r"|holds_over_\d+(?:\.\d+)?s(?:_at_end)?|forced_release_count|rest_insertions|dense_missed|unmatched_tail"
)


def higher_is_better(name: str) -> bool | None:
    """Counts, signed errors, ratios centred at one, etc. have no default order."""
    if name.startswith(("reference_", "onset_shift_")):
        return None
    if _HIGH.fullmatch(name):
        return True
    if _LOW.fullmatch(name):
        return False
    return None


def select_models(reports: Iterable[BenchmarkReport]) -> dict[str, list[str]]:
    """Rank each metric best first using identical supported seed-track pairs."""
    items = list(reports)
    if not items:
        return {}
    table = compare_reports(items)
    if table["mode"] != "free" or table["split"] != "val" or items[0].get("full_split") is not True:
        raise ValueError("Model selection requires a full free-generation validation split")
    rankings = {}
    for name, values in table["metrics"].items():
        high = higher_is_better(name)
        if high is None or None in values.values():
            continue
        # An error defined only for matched notes can look better by dropping
        # hard songs. Do not rank means computed on different song subsets.
        support = [
            {
                (seed, track)
                for seed, result in item["seed_results"].items()
                for track, row in result["tracks"].items()
                if row.get(name) is not None
            }
            for item in items
        ]
        # Limited audio panels provide diagnostics, never a full-split leaderboard.
        if name.endswith("_f1_gain") and any(
            set(item.get("audio_selection", ())) != item["tracks"].keys() for item in items
        ):
            continue
        if support[0] and all(tracks == support[0] for tracks in support[1:]):
            # Stable ties follow model id, independent of input file order.
            ids = sorted(values)
            rankings[name] = sorted(ids, key=values.__getitem__, reverse=high)
    return rankings
