"""Check frozen labels against a training recipe without decoding audio or importing torch."""

import math
from collections import Counter
from pathlib import Path

from audiolab.config import Recipe
from audiolab.model.tokenizer import EventTokenizer
from audiolab.types.charts import onset_times
from audiolab.types.datasets import SPLITS
from audiolab.utils.datasets import load_vocabulary, open_index, read_chart, verify_audio

from .difficulty import chart_rating, difficulty_stats


def inspect_dataset(
    path: Path, recipe: Recipe, vocabulary: Path | None = None, verify: bool = False
) -> dict:
    corpus = open_index(path)
    tables = {key: Counter() for key in SPLITS}
    vocab = load_vocabulary(vocabulary, corpus) if vocabulary else None
    tokenizer = EventTokenizer(vocab) if vocab else None
    conditioned = recipe.loss.stage == "ar" and recipe.model.requires_difficulty
    for track in corpus.tracks:
        if conditioned:
            chart_rating(track)
        if verify:
            verify_audio(track)
        stats = tables[track.split]
        chart = read_chart(track)
        stats.update(tracks=1, events=len(chart.events))
        if tokenizer:
            tokens = tokenizer.encode(chart.events)
            stats["unknown"] += tokens.count(tokenizer.unknown)
            stats["unknown_with_hold"] += sum(
                i == tokenizer.unknown and any(a.kind.startswith("hold_") for a in e.actions)
                for e, i in zip(chart.events, tokens, strict=True)
            )
        if recipe.loss.stage != "ar":
            times = onset_times(chart)
            cells = [math.floor(t / recipe.model.grid_seconds) for t in times]
            count = sum(
                b - a < recipe.decode.min_gap - 1e-12
                for a, b in zip(times, times[1:], strict=False)
            )
            stats.update(
                attacks=len(times),
                grid_collisions=len(cells) - len(set(cells)),
                close_pairs=count,
                tracks_with_close_pairs=int(count > 0),
            )
            size = len(times)
        else:
            size = len(chart.events)
        stats["over_event_limit"] += size > recipe.decode.max_events
    result = dict(
        dataset=corpus.fingerprint,
        stage=recipe.loss.stage,
        partitions=tables,
        vocab_size=len(vocab) if vocab else None,
        audio_verified=verify,
    )
    if conditioned:
        mean, std = difficulty_stats(corpus.subset("train"))
        result["difficulty"] = dict(mean=mean, std=std)
    return result
