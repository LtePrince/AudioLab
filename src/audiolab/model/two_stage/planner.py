"""Dense onset queries independent of the spectral frame and encoder stride."""

import torch
from torch import Tensor, nn

from audiolab.config import TwoStageConfig
from audiolab.model.encoder import interpolate
from audiolab.types.models import AudioMemory, Plan


class Planner(nn.Module):
    def __init__(self, config: TwoStageConfig):
        super().__init__()
        self.step = config.grid_seconds
        width = min(config.dim, 32)
        self.projection = nn.Linear(config.dim, width)
        self.readout = nn.Sequential(nn.Linear(width + 2, width), nn.GELU(), nn.Linear(width, 2))

    def forward(self, memory: AudioMemory, durations: Tensor) -> Plan:
        last = (durations.double() / self.step).floor().long()
        width = int(last.max()) + 1
        if width * len(durations) > 1_000_000:
            raise ValueError(
                "Planner grid exceeds one million cells. Use shorter batches or increase grid_seconds."
            )
        cells = torch.arange(width, device=durations.device)
        anchors = AudioMemory(self.projection(memory.hidden), memory.seconds, memory.valid)
        parts = []
        for indices in cells.split(4096):
            center = (indices.double() + 0.5) * self.step
            queries = center.minimum(durations[:, None])
            local, distance = interpolate(anchors, queries)
            parts.append(self.readout(torch.cat([local, distance], dim=-1)))
        logits, delta = torch.cat(parts, dim=1).unbind(-1)
        return Plan(logits, delta.sigmoid(), cells[None] <= last[:, None])
