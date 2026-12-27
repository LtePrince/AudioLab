"""Batch budgets bound actual padded shapes. No training samples are dropped."""

import math
from random import Random

from torch.utils.data import Sampler


class LengthBatchSampler(Sampler[list[int]]):
    def __init__(self, ds, settings, grid_seconds=None, shuffle=True):
        self.ds = ds
        self.settings = settings
        self.grid_seconds = grid_seconds
        self.shuffle = shuffle

    def _cost(self, track):
        duration = self.ds.output_duration(track)
        return (
            self.ds.extractor.frame_count(duration),
            max(track.timestamp_count, len(track.onsets or ())),
            math.floor(duration / self.grid_seconds) + 1 if self.grid_seconds else 0,
        )

    def __iter__(self):
        cfg = self.settings
        limits = cfg.max_frames, cfg.max_events, cfg.max_cells
        rng = Random(self.ds.seed + self.ds.epoch)
        costs = [self._cost(t) for t in self.ds.tracks]
        order = list(range(len(costs)))
        if self.shuffle:
            rng.shuffle(order)
        batches = []
        width = cfg.batch_size * cfg.bucket_size
        for start in range(0, len(order), width):
            ids = order[start : start + width]
            if self.shuffle and cfg.batch_size > 1:
                ids.sort(key=costs.__getitem__)
            batch = []
            maxima = (0, 0, 0)
            for i in ids:
                if any(cap and value > cap for cap, value in zip(limits, costs[i], strict=True)):
                    raise ValueError(
                        f"Sample {self.ds.tracks[i].id} exceeds loader budget: {costs[i]}"
                    )
                peak = tuple(max(a, b) for a, b in zip(maxima, costs[i], strict=True))
                if len(batch) == cfg.batch_size or any(
                    cap and value * (len(batch) + 1) > cap
                    for cap, value in zip(limits, peak, strict=True)
                ):
                    batches.append(batch)
                    batch = []
                    peak = costs[i]
                batch.append(i)
                maxima = peak
            if batch:
                batches.append(batch)
        if self.shuffle and cfg.batch_size > 1:
            rng.shuffle(batches)
        yield from batches

    def __len__(self):
        return sum(1 for _ in self)
