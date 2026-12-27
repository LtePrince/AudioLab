from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..encoder import EncoderConfig


@dataclass(frozen=True)
class BaseModelConfig(EncoderConfig, ABC):
    decoder_layers: int = 3

    @abstractmethod
    def validate_route(self): ...

    def __post_init__(self):
        super().__post_init__()
        if self.decoder_layers <= 0:
            raise ValueError("At least one decoder layer required")
        self.validate_route()
