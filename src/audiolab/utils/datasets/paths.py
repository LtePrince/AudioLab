"""Default dataset locations shared by the CLI, HTTP server and offline commands."""

from pathlib import Path

from audiolab.utils.constants import RAW_CHARTS


def raw_collection(datasets: Path, name: str) -> Path:
    return datasets / RAW_CHARTS / name


def default_corpus(datasets: Path) -> Path:
    return datasets / "corpora" / "4k_v1"


def vocabulary_for(corpus: Path) -> Path:
    """Resolve the vocabulary beside the corpora directory or a standalone corpus."""
    directory = corpus if corpus.is_dir() or corpus.suffix != ".json" else corpus.parent
    root = directory.parent
    if root.name == "corpora":
        root = root.parent
    return root / "vocabularies" / f"{directory.name}_full"
