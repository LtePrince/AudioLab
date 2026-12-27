"""Exercise the boundaries between projections, training corpora and event exports."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from audiolab.cli.main import main
from audiolab.corpus.validation import read_fixed_splits, validate_replacement
from audiolab.types.datasets import CORPUS_INDEX
from audiolab.utils.charts import chart_to_dict
from audiolab.utils.datasets import (
    default_corpus,
    open_index,
    raw_collection,
    read_chart,
    read_projected,
    vocabulary_for,
)
from audiolab.utils.files import digest, file_hash, read_object, write_json


@pytest.mark.parametrize("format_id", [None, "audiolab.4k-index/1", "audiolab.4k-index/2"])
def test_only_current_corpora_can_be_read_reused_or_replaced(tmp_path, format_id):
    root = tmp_path / "corpus"
    manifest = {} if format_id is None else {"format": format_id}
    write_json(root / "manifest.json", manifest)
    write_json(root / "splits.json", {"train": [], "val": [], "test": []})
    for operation in (open_index, read_fixed_splits, validate_replacement):
        with pytest.raises(ValueError, match=CORPUS_INDEX):
            operation(root)


def test_corpus_reads_physical_charts_and_keeps_training_identity(tiny_library):
    root, _ = tiny_library
    corpus = open_index(root)
    assert read_fixed_splits(root) == read_fixed_splits(root / "splits.json")
    assert corpus.training_fingerprint == digest(
        sorted(
            (t.id, t.recording, t.audio_hash, t.chart_hash, t.style) for t in corpus.subset("train")
        )
    )
    with pytest.raises(ValueError, match="projected"):
        read_projected(root)

    track = corpus.tracks[0]
    chart = read_chart(track)
    assert len(chart.events) == track.timestamp_count
    # A valid event export still cannot be used as a physical training chart.
    write_json(track.chart, chart_to_dict(chart))
    with pytest.raises(ValueError, match="PGR v3"):
        read_chart(replace(track, chart_hash=file_hash(track.chart)))


def test_dataset_layout(tmp_path):
    for name in ("phigros", "outsources"):
        assert raw_collection(tmp_path, name) == tmp_path / "rawchart" / name
    assert default_corpus(tmp_path) == tmp_path / "corpora/4k_v1"
    for location in ("corpora/4k_v1", "corpora/alternate", "standalone"):
        path = tmp_path / location
        expected = tmp_path / "vocabularies" / f"{path.name}_full"
        assert vocabulary_for(path) == vocabulary_for(path / "manifest.json") == expected


@pytest.mark.parametrize(
    ("field", "error"),
    [
        ("chart", "charts directory"),
        ("audio", "asset path"),
        ("timestamp_count", "track dimensions"),
        ("split_source", "projection sources"),
    ],
)
def test_corpus_requires_projection_references_and_timestamps(tiny_library, field, error):
    corpus, _ = tiny_library
    manifest = corpus / "manifest.json"
    index = read_object(manifest)
    assert all(
        not Path(row[name]).is_absolute() for name in ("audio", "chart") for row in index["tracks"]
    )
    row = index["tracks"][0]
    if field == "chart":
        row["chart"] = "../other/charts/0.json"
    elif field == "audio":
        row["audio"] = str((corpus / row["audio"]).resolve())
    elif field == "timestamp_count":
        row["event_count"] = row.pop("timestamp_count")
    else:
        del index["split_source"]

    # Recompute the digest so the format validation runs after the integrity check.
    index.pop("fingerprint")
    index["fingerprint"] = digest({"index": index, "splits": read_object(corpus / "splits.json")})
    write_json(manifest, index)
    with pytest.raises(ValueError, match=error):
        open_index(corpus)


def test_cli_inspect_corpus(tiny_library, capsys):
    corpus, vocabulary = tiny_library
    assert (
        main(
            [
                "inspect",
                "--corpus",
                str(corpus),
                "--config",
                "configs/smoke-ar.toml",
                "--vocabulary",
                str(vocabulary),
                "--verify-audio",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["audio_verified"]
    assert result["partitions"]["train"]["tracks"] == 3
    assert result["dataset"] == open_index(corpus).fingerprint
