"""Assemble the requested task. No indexing of source data and no label fitting."""

import torch
from torch.utils.data import DataLoader

from audiolab.config import Recipe
from audiolab.model.frontend import LogMelExtractor
from audiolab.model.tokenizer import EventTokenizer
from audiolab.types.datasets import Corpus

from .collator import (
    ArrangerCollator,
    EventARCollator,
    JointCollator,
    PlannerCollator,
    collate_audio,
)
from .dataset import ArrangerDataset, AudioDataset, EventARDataset, PlannerDataset
from .dataset.base import FeatureExtractor
from .difficulty import chart_rating
from .sampler import LengthBatchSampler
from .transforms import Compose, PairTransform, RandomSpeed


def build_loader(
    corpus: Corpus,
    recipe: Recipe,
    split: str,
    *,
    tokenizer: EventTokenizer | None = None,
    audio_only: bool = False,
    extractor: FeatureExtractor | None = None,
    transform: PairTransform | None = None,
) -> DataLoader:
    """Add any explicit training transform after the recipe's optional speed jitter."""
    cfg = recipe.loader
    training = split == "train" and not audio_only
    tracks = corpus.subset(split)
    if not tracks:
        raise ValueError(f"No records in split {split}")
    stage = "audio" if audio_only else recipe.loss.stage
    if transform is not None and not training:
        raise ValueError("Paired transforms are only available during training")
    if training and cfg.speed_jitter:
        jitter = RandomSpeed(1 - cfg.speed_jitter, 1 + cfg.speed_jitter)
        transform = jitter if transform is None else Compose((jitter, transform))
    args = (tracks, LogMelExtractor(recipe.audio) if extractor is None else extractor)
    kwargs = dict(
        transform=transform,
        seed=recipe.train.seed,
        cache_bytes=(cfg.cache_mb << 20) // max(1, cfg.workers),
    )
    match stage:
        case "audio":
            ds = AudioDataset(*args, **kwargs)
            collate = collate_audio
        case "ar":
            if tokenizer is None:
                raise ValueError("An event tokenizer is required")
            if recipe.model.requires_difficulty:
                for track in tracks:
                    chart_rating(track)
            ds = EventARDataset(*args, tokenizer=tokenizer, **kwargs)
            collate = EventARCollator(
                tokenizer.bos, requires_difficulty=recipe.model.requires_difficulty
            )
        case "planner":
            ds = PlannerDataset(*args, **kwargs)
            collate = PlannerCollator()
        case "arranger" | "joint":
            if any(t.onsets is not None for t in tracks) and (stage != "arranger" or not training):
                raise ValueError("Predicted cues belong to arranger training only")
            ds = ArrangerDataset(*args, tolerance=cfg.cue_tolerance, **kwargs)
            collate = JointCollator() if stage == "joint" else ArrangerCollator()
        case _:
            raise ValueError(stage)
    grid = recipe.model.grid_seconds if stage in {"planner", "joint"} else None
    sampler = LengthBatchSampler(ds, cfg, grid, shuffle=training)
    return DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=collate,
        num_workers=cfg.workers,
        multiprocessing_context="spawn" if cfg.workers else None,
        timeout=120 if cfg.workers else 0,
        prefetch_factor=cfg.prefetch if cfg.workers else None,
        generator=torch.Generator().manual_seed(recipe.train.seed),
    )
