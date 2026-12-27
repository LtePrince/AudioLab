"""Seed and restore random streams for reproducible training."""

import random

import numpy as np
import torch


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng(device):
    kind, keys, pos, gauss, cache = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(kind, keys.tolist(), pos, gauss, cache),
        cpu=torch.random.get_rng_state(),
        gpu=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def restore_rng(values, device):
    random.setstate(values["python"])
    kind, keys, pos, gauss, cache = values["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, gauss, cache))
    torch.random.set_rng_state(values["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(values["gpu"], device)
