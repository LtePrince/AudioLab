"""Condition encoders and feature modulation independent of a generation route."""

from .adaln import AdaLN
from .difficulty import DifficultyEmbedding

__all__ = ["AdaLN", "DifficultyEmbedding"]
