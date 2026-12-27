"""Input IDs share the vocabulary numbering. EOS is a target only."""

from torch import Tensor, nn


class EventEmbedding(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        if vocab_size < 1:
            raise ValueError("Empty event vocabulary")
        self.table = nn.Embedding(vocab_size + 3, dim)

    def forward(self, ids: Tensor) -> Tensor:
        return self.table(ids)
