"""Resolve lane contacts without rerouting rejected notes."""

from collections import defaultdict
from dataclasses import asdict, dataclass

from audiolab.types.charts import SourceNote

from ..config import ProjectionSettings


@dataclass(slots=True)
class MappedNote:
    """A candidate keeps its original index even when the projection rejects it."""

    index: int
    source: SourceNote
    lane: int
    tie: bool
    reason: str = "accepted"
    blocked_by: int | None = None

    @property
    def keep(self) -> bool:
        return self.reason == "accepted"

    def decision(self) -> dict:
        record = {
            "source_index": self.index,
            **asdict(self.source),
            "lane": self.lane,
            "keep": self.keep,
            "tie": self.tie,
            "reason": self.reason,
        }
        if self.blocked_by is not None:
            record["blocked_by"] = self.blocked_by

        return record


def reject_overlapping_holds(mapped: list[MappedNote]) -> None:
    """Keep the earliest whole hold on each lane, allowing adjacent intervals."""
    holds = [item for item in mapped if item.source.kind == "hold"]
    holds.sort(key=lambda item: item.source.time)

    active: dict[int, MappedNote] = {}

    for hold in holds:
        previous = active.get(hold.lane)

        if previous is not None and hold.source.time < previous.source.end:
            hold.reason = "overlapping_hold"
            hold.blocked_by = previous.index
        else:
            active[hold.lane] = hold


def group_contacts(
    mapped: list[MappedNote],
    *,
    count_releases: bool,
) -> dict[tuple[float, int], list[MappedNote]]:
    """A hold may reserve two contacts, both referring to the same note."""
    groups = defaultdict(list)

    for item in mapped:
        groups[item.source.time, item.lane].append(item)

        if count_releases and item.source.end is not None:
            groups[item.source.end, item.lane].append(item)

    return groups


def resolve_conflicts(mapped: list[MappedNote], settings: ProjectionSettings) -> list[dict]:
    """Reserve hold endpoints first, then admit other contacts in source order."""
    reject_overlapping_holds(mapped)
    groups = group_contacts(mapped, count_releases=settings.count_releases)
    limit = settings.max_actions_per_lane
    conflicts = []

    for (time, lane), group in sorted(groups.items()):
        blockers = [
            item.blocked_by
            for item in group
            if item.blocked_by is not None and item.source.time == time
        ]

        rules = []
        if blockers:
            rules.append("overlapping_hold")
        if len(group) > limit:
            rules.append("action_limit")
        if not rules:
            continue

        candidates = [item for item in group if item.keep]
        candidates.sort(key=lambda item: item.source.kind != "hold")

        for item in candidates[limit:]:
            if item.source.kind == "hold":
                raise ValueError("cannot discard an accepted hold endpoint")

            item.reason = "action_limit"

        # Include the earlier hold that blocked a new start, once per group.
        indices = [item.index for item in group]
        before = list(dict.fromkeys(blockers + indices))
        conflicts.append(describe_conflict(time, lane, rules, before, mapped))

    return conflicts


def describe_conflict(
    time: float,
    lane: int,
    rules: list[str],
    before: list[int],
    mapped: list[MappedNote],
) -> dict:
    """Count a rejected hold only at its start, never again at release."""
    kept = []
    removed = []
    previously_removed = []

    for index in before:
        item = mapped[index]
        if item.keep:
            kept.append(index)
        elif item.source.time == time:
            removed.append(index)
        else:
            previously_removed.append(index)

    return {
        "time": time,
        "lane": lane,
        "rules": rules,
        "before": before,
        "kept": kept,
        "removed": removed,
        "previously_removed": previously_removed,
        "decisions": [mapped[index].decision() for index in before],
    }
