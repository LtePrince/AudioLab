from dataclasses import dataclass

from .base import BaseModelConfig


@dataclass(frozen=True)
class TwoStageConfig(BaseModelConfig):
    route: str = "two-stage"
    grid_seconds: float = 0.002
    context: int = 128

    def validate_route(self):
        if self.route != "two-stage" or self.grid_seconds <= 0 or self.context < 1:
            raise ValueError("Invalid two-stage configuration")
