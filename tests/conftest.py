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
