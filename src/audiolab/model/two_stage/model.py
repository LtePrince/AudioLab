"""Assembly only. The task provides the arranger's conditioning times."""

from torch import nn

from audiolab.config import TwoStageConfig
from audiolab.model.encoder import build_encoder
from audiolab.types.models import AudioBatch, AudioMemory, Plan

from .arranger import Arranger
from .planner import Planner


class TwoStage(nn.Module):
    def __init__(self, config: TwoStageConfig):
        super().__init__()
        self.config = config
        self.encoder = build_encoder(config)
        self.planner = Planner(config)
        self.arranger = Arranger(config)

    def encode(self, audio: AudioBatch) -> AudioMemory:
        return self.encoder(audio)

    def forward(self, audio: AudioBatch) -> tuple[AudioMemory, Plan]:
        memory = self.encode(audio)
        return memory, self.planner(memory, audio.durations)
