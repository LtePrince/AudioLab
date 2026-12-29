"""Select the compute device and move tensor batches."""

from dataclasses import fields, is_dataclass, replace

import torch


def device_for(value):
    device = torch.device(value)
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"Unavailable CUDA device {value}")
        return torch.device(
            "cuda", device.index if device.index is not None else torch.cuda.current_device()
        )
    if device.type != "cpu":
        raise ValueError("Choose cpu or cuda[:index]")
    return torch.device("cpu")


def to_device(value, device):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if not is_dataclass(value):
        raise TypeError("Expected a tensor batch")
    return replace(
        value, **{f.name: to_device(getattr(value, f.name), device) for f in fields(value)}
    )
