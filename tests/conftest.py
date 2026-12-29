"""Integration fixtures use isolated generated audio, never the local user library."""

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture
def tiny_library(tmp_path):
    from audiolab.corpus import build_corpus, build_vocabulary
    from audiolab.preprocessing import generate_synthetic, project_4k

    raw = generate_synthetic(tmp_path / "rawchart" / "synthetic")
    projected = tmp_path / "processed" / "synthetic"
    ds = tmp_path / "corpora" / "4k_v1"
    vocab = tmp_path / "vocabularies" / "4k_v1_full"
    project_4k([raw], projected)
    build_corpus([projected], ds)
    build_vocabulary(ds, vocab)
    return ds, vocab


@pytest.fixture
def rated_library(tiny_library):
    """Keep the small corpus split and action labels, add per-chart ratings."""
    from audiolab.utils.files import digest, read_object, write_json

    ds, vocab = tiny_library
    ratings = {"three": 12, "silence": 14, "chord": 16, "spaced": 11.6, "irregular": 15.3}
    index = read_object(ds / "manifest.json")
    del index["fingerprint"]
    for item in index["tracks"]:
        item["difficulty"] = ratings[item["id"]]
    index["fingerprint"] = digest({"index": index, "splits": read_object(ds / "splits.json")})
    write_json(ds / "manifest.json", index)
    return ds, vocab
