"""Compose immutable projected manifests into a reference-only corpus."""

import os
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from audiolab.utils.datasets import read_projected, write_corpus
from audiolab.utils.files import file_hash, publish

from .config import CorpusConfig, FilterSettings
from .filtering import accepts
from .splitting import assign_splits
from .stratification import DifficultyStratifiedSplit, SplitStrategy
from .validation import read_fixed_splits, validate_replacement


def _collect(
    sources: list[Path],
    root: Path,
    filters: FilterSettings,
) -> tuple[list[dict], dict, list[dict]]:
    rows = []
    origins = []
    projection = None
    for path in sources:
        manifest = read_projected(path)
        if projection is not None and projection != manifest.projection:
            raise ValueError(f"incompatible projection settings: {path}")
        projection = manifest.projection
        origins.append(
            {
                "root": os.path.relpath(manifest.root, root),
                "fingerprint": manifest.fingerprint,
            }
        )

        for source in manifest.tracks:
            if not accepts(source, filters):
                continue
            if file_hash(manifest.root / source["chart"]) != source["chart_hash"]:
                raise ValueError(f"chart checksum changed for {source['id']}")
            row = source.copy()
            for name in ("chart", "audio", "picture"):
                if name in source:
                    row[name] = os.path.relpath(manifest.root / source[name], root)
            rows.append(row)

    if not rows:
        raise ValueError("no tracks selected for this corpus")

    # Qualify only ambiguous IDs, keeping unrelated IDs and parent references stable.
    counts = Counter(row["id"] for row in rows)
    for row in rows:
        if counts[row["id"]] > 1:
            row["id"] = f"{row['source']}:{row['source_id']}"
    return rows, projection, origins


@dataclass(frozen=True, slots=True)
class CorpusBuilder:
    config: CorpusConfig = CorpusConfig()
    splitter: SplitStrategy = field(default_factory=DifficultyStratifiedSplit)

    def build(
        self,
        sources: list[Path],
        output: Path,
        *,
        splits: Path | None = None,
        replace: bool = False,
    ) -> dict:
        fixed = read_fixed_splits(splits)
        output = Path(output)
        with publish(output, sources=sources, replace=replace) as root:
            rows, projection, origins = _collect(sources, root, self.config.filter)
            partition = assign_splits(rows, self.config.split, fixed, strategy=self.splitter)
            for row in rows:
                # Raw hints constrain the split. Only splits.json determines membership.
                row.pop("split", None)
            split_source = {
                "sources": origins,
                "filter": asdict(self.config.filter),
                "algorithm": self.splitter.algorithm,
                "settings": asdict(self.config.split),
                "fixed": fixed,
            }
            corpus = write_corpus(root, rows, partition, projection, split_source)
            if replace and output.exists():
                validate_replacement(output)
            return {
                "tracks": len(corpus.tracks),
                "split_sizes": {name: len(ids) for name, ids in partition.items()},
                "fingerprint": corpus.fingerprint,
            }


def build_corpus(
    sources: list[Path],
    output: Path,
    config: CorpusConfig | None = None,
    *,
    splits: Path | None = None,
    replace: bool = False,
) -> dict:
    return CorpusBuilder(config or CorpusConfig()).build(
        sources, output, splits=splits, replace=replace
    )
