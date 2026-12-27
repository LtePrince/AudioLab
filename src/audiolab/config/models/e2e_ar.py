from dataclasses import dataclass

from .base import BaseModelConfig


@dataclass(frozen=True)
class EventARConfig(BaseModelConfig):
    route: str = "e2e-AR"
    mixtures: int = 8

    def validate_route(self):
        if self.route != "e2e-AR" or self.mixtures <= 0:
            raise ValueError("Invalid event AR configuration")
