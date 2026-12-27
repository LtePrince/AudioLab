"""A task supplies (objective, independent sums and counts). No route logic."""

import math
from collections import defaultdict
from time import monotonic

import torch

from audiolab.runtime.device import to_device
from audiolab.types.training import LossOutput


def optimizer_for(model, settings):
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("Training stage has no trainable weights")
    return torch.optim.AdamW(parameters, lr=settings.lr, weight_decay=settings.weight_decay)


def run_epoch(model, loader, objective, *, device, epoch, optimizer=None, clip_grad=1.0):
    training = optimizer is not None
    start = monotonic()
    model.train(training)
    if training:
        for child in model.children():
            if not any(p.requires_grad for p in child.parameters()):
                child.eval()
    loader.dataset.set_epoch(epoch)
    sums = defaultdict(float)
    counts = defaultdict(int)
    steps = examples = 0
    batch_loss = 0.0
    norm_sum = 0.0
    with torch.set_grad_enabled(training):
        for data in loader:
            batch = to_device(data, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            result: LossOutput = objective(model, batch)
            scalar = float(result.loss.detach())
            if not math.isfinite(scalar):
                raise FloatingPointError("Nonfinite objective")
            for key, (numerator, weight) in result.stats.items():
                amount, n = float(numerator.detach()), int(weight)
                if not math.isfinite(amount) or n < 0:
                    raise FloatingPointError(f"Invalid statistic {key}")
                sums[key] += amount
                counts[key] += n
            if training:
                result.loss.backward()
                norm_sum += float(
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), clip_grad, error_if_nonfinite=True
                    )
                )
                optimizer.step()
            steps += 1
            examples += batch.audio.mel.size(0)
            batch_loss += scalar
    if not steps:
        raise ValueError("No samples to process")
    metrics = {k: sums[k] / n if n else None for k, n in counts.items()}
    metrics["step_loss"] = batch_loss / steps
    if training:
        metrics["grad_norm"] = norm_sum / steps
    return dict(
        metrics=metrics,
        support=dict(counts),
        updates=steps if training else 0,
        examples=examples,
        seconds=monotonic() - start,
    )
