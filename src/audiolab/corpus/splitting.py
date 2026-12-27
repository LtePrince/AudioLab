"""Partition charts without leaking a recording or a copy of its audio across splits."""

from collections import defaultdict
from math import isfinite

from audiolab.types.datasets import SPLITS

from .config import SplitSettings
from .stratification import DifficultyStratifiedSplit, SplitPool, SplitStrategy


def _fixed_labels(tracks: list[dict], fixed: dict[str, list[str]]) -> dict[str, str]:
    """Accept an unqualified source ID only if it identifies a single chart."""
    ids = set()
    short_ids = defaultdict(list)

    for track in tracks:
        for field in ("id", "source_id", "recording", "audio_hash"):
            if not isinstance(track.get(field), str) or not track[field].strip():
                raise ValueError(f"invalid {field} for track {track.get('id')!r}")

        key = track["id"]
        if key in ids:
            raise ValueError(f"duplicate chart ID {key}")
        ids.add(key)
        short_ids[track["source_id"]].append(key)

    labels = {}
    for name, keys in fixed.items():
        if name not in SPLITS or not isinstance(keys, list):
            raise ValueError(f"invalid fixed split {name}")

        for key in keys:
            if not isinstance(key, str) or (key not in ids and key not in short_ids):
                raise ValueError(f"unknown ID in fixed splits: {key!r}")
            if key not in ids:
                choices = short_ids[key]
                if len(choices) != 1:
                    raise ValueError(f"ambiguous split ID {key}. Qualify it with its source")
                key = choices[0]
            if key in labels:
                raise ValueError(f"duplicate fixed split for {key}")
            labels[key] = name

    return labels


def _recording_groups(tracks: list[dict]) -> dict[str, str]:
    """Link recording names that share audio, including transitive matches."""
    first_recording = {}
    links = defaultdict(set)

    for track in tracks:
        recording = track["recording"]
        other = first_recording.setdefault(track["audio_hash"], recording)
        links[recording].add(other)
        links[other].add(recording)

    # The smallest recording name is stable even if the manifest order changes.
    groups = {}
    for root in sorted(links):
        if root in groups:
            continue
        pending = [root]
        while pending:
            recording = pending.pop()
            if recording not in groups:
                groups[recording] = root
                pending.extend(links[recording])

    return groups


def assign_splits(
    tracks: list[dict],
    settings: SplitSettings,
    fixed: dict[str, list[str]] | None = None,
    *,
    strategy: SplitStrategy | None = None,
) -> dict[str, list[str]]:
    """Respect fixed labels, stratify free groups and emit IDs in manifest order."""
    if fixed is not None and not isinstance(fixed, dict):
        raise ValueError("expected a split-to-ID mapping")

    labels = _fixed_labels(tracks, fixed or {})
    groups = _recording_groups(tracks)
    assignments = {}
    difficulties = defaultdict(list)

    for track in tracks:
        key = track["id"]
        group = groups[track["recording"]]
        difficulty = track.get("difficulty")
        if difficulty is not None and (
            type(difficulty) not in (int, float) or not isfinite(difficulty)
        ):
            raise ValueError(f"invalid difficulty for {key}")
        difficulties[group].append(difficulty)
        train_only = track.get("parent") or track.get("onsets") is not None

        for label in (labels.get(key), track.get("split"), "train" if train_only else None):
            if label is None:
                continue
            if label not in SPLITS:
                raise ValueError(f"unknown split {label!r} for {key}")
            if assignments.setdefault(group, label) != label:
                raise ValueError(f"conflicting splits for recording {group} at {key}")

    remaining = difficulties.keys() - assignments.keys()
    if remaining:
        locked = {name: [] for name in SPLITS}
        for group, label in assignments.items():
            locked[label].extend(difficulties[group])
        pool = SplitPool(
            groups={key: tuple(difficulties[key]) for key in sorted(remaining)},
            fixed={name: tuple(values) for name, values in locked.items()},
        )
        labels = (strategy or DifficultyStratifiedSplit()).split(pool, settings)
        if set(labels) != remaining or any(value not in SPLITS for value in labels.values()):
            raise ValueError("split strategy must assign every remaining recording group once")
        assignments.update(labels)

    result = {name: [] for name in SPLITS}
    for track in tracks:
        group = groups[track["recording"]]
        result[assignments[group]].append(track["id"])

    return result
