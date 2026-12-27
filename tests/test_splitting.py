"""Chart-difficulty quantiles, recording isolation and reproducible ties."""

from collections import Counter

import pytest

from audiolab.corpus import SplitSettings
from audiolab.corpus.splitting import assign_splits


def _row(i, rating=None, recording=None):
    key = str(i)
    row = dict(id=key, source_id=key, recording=recording or key, audio_hash=key, level="IN")
    if rating is not None:
        row["difficulty"] = rating
    return row


def test_sparse_ratings_match_the_full_distribution_at_every_threshold():
    # Every rating occurs fewer than 20 times. Rounding test counts per rating loses coverage.
    rows = [_row(i, 10 + (i // 6) / 10) for i in range(300)]
    parts = assign_splits(rows, SplitSettings())
    assert {name: len(ids) for name, ids in parts.items()} == {"train": 255, "val": 30, "test": 15}
    for ids in parts.values():
        for cutoff in range(6, 301, 6):
            observed = sum(int(key) < cutoff for key in ids)
            assert abs(observed - cutoff * len(ids) / len(rows)) <= 1


def test_fixed_counts_and_unknown_ratings_are_balanced_too():
    ratings = (13.4, 13.5, 13.6, None)
    rows = [_row(i, ratings[i // 20]) for i in range(80)]
    fixed = {"val": ["1", "4"], "test": ["68"]}
    parts = assign_splits(rows, SplitSettings(), fixed)
    assert {"1", "4"} <= set(parts["val"])
    assert "68" in parts["test"]
    for name, count in (("train", 17), ("val", 2), ("test", 1)):
        actual = Counter(rows[int(key)].get("difficulty") for key in parts[name])
        assert actual == {rating: count for rating in ratings}


def test_multi_level_recordings_are_kept_whole_and_counted_per_rating():
    rows = [_row(i, 12 + i % 2, f"song-{i // 2}") for i in range(80)]
    parts = assign_splits(rows, SplitSettings())
    for name, count in (("train", 34), ("val", 4), ("test", 2)):
        ids = parts[name]
        assert Counter(int(key) % 2 for key in ids) == {0: count, 1: count}
        assert all(str(int(key) ^ 1) in ids for key in ids)


def test_large_group_gets_space_before_filling_the_small_splits():
    rows = [_row(i, i, "album" if i >= 2 else None) for i in range(10)]
    parts = assign_splits(rows, SplitSettings(val_percent=10, test_percent=10))
    assert parts["train"] == [str(i) for i in range(2, 10)]
    assert len(parts["val"]) == len(parts["test"]) == 1


def test_seed_breaks_ties_independently_of_input_order():
    rows = [_row(i, 14.7) for i in range(40)]
    parts = assign_splits(rows, SplitSettings())
    reversed_parts = assign_splits(rows[::-1], SplitSettings())
    assert parts == {name: keys[::-1] for name, keys in reversed_parts.items()}
    assert parts != assign_splits(rows, SplitSettings(seed=43))
    assert assign_splits(rows, SplitSettings(val_percent=0, test_percent=0)) == {
        "train": [row["id"] for row in rows],
        "val": [],
        "test": [],
    }


@pytest.mark.parametrize("rating", [True, "IN", float("nan"), float("inf")])
def test_invalid_rating_is_rejected(rating):
    with pytest.raises(ValueError, match="invalid difficulty for 0"):
        assign_splits([_row(0, rating)], SplitSettings())


def test_concentrated_fixed_ratings_reserve_their_nearest_quantiles():
    rows = [_row(i, rating) for i, rating in enumerate([14.3] * 45 + [14.4] * 5 + [15.5] * 50)]
    fixed = [str(i) for i in range(45, 50)]
    parts = assign_splits(rows, SplitSettings(), {"val": fixed})
    assert len(parts["val"]) == 10
    assert set(fixed) <= set(parts["val"])
    free = [rows[int(key)]["difficulty"] for key in parts["val"] if key not in fixed]
    assert abs(free.count(14.3) - free.count(15.5)) == 1
