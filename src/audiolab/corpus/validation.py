"""Checks performed at corpus publication time."""

from pathlib import Path

from audiolab.types.datasets import SPLITS
from audiolab.utils.datasets import open_index
from audiolab.utils.files import artifact_path, read_object


def read_fixed_splits(path: Path | None) -> dict[str, list[str]]:
    """Use a split mapping or recover the partition of a verified existing corpus."""
    if path is None:
        return {}

    path = artifact_path(path)
    if path.name != "manifest.json":
        data = read_object(path)
        if data.keys() <= set(SPLITS):
            return data
    corpus = open_index(path)
    return {name: [track.id for track in corpus.subset(name)] for name in SPLITS}


def validate_replacement(root: Path) -> None:
    """Only a previously published two-file corpus can be replaced in place."""
    expected = {"manifest.json", "splits.json"}
    files = list(root.iterdir())
    if {p.name for p in files} != expected or any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError(f"unexpected files in corpus: {root}")

    open_index(root)
