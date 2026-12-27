"""Build training corpora and vocabularies independently of projection and models."""

from .augmentation import augment
from .builder import CorpusBuilder, build_corpus
from .config import CorpusConfig, FilterSettings, SplitSettings, VocabularySettings
from .stratification import DifficultyStratifiedSplit, SplitPool, SplitStrategy
from .vocabulary import VocabularyBuilder, build_vocabulary, select_vocabulary, theory_code

__all__ = [
    "CorpusBuilder",
    "CorpusConfig",
    "DifficultyStratifiedSplit",
    "FilterSettings",
    "SplitPool",
    "SplitSettings",
    "SplitStrategy",
    "VocabularyBuilder",
    "VocabularySettings",
    "augment",
    "build_corpus",
    "build_vocabulary",
    "select_vocabulary",
    "theory_code",
]
