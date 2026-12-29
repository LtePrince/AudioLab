from dataclasses import dataclass

from .base import BaseModelConfig


@dataclass(frozen=True)
class EventARConfig(BaseModelConfig):
    route: str = "e2e-AR"
    mixtures: int = 8
    difficulty_embedding: str = "none"
    difficulty_fusion: str = "none"
    difficulty_dim: int = 32

    @property
    def requires_difficulty(self) -> bool:
        return self.difficulty_fusion == "adaln"

    def validate_route(self):
        if self.route != "e2e-AR" or self.mixtures <= 0:
            raise ValueError("Invalid event AR configuration")
        if (self.difficulty_embedding, self.difficulty_fusion) not in (
            ("none", "none"),
            ("mlp", "adaln"),
        ):
            raise ValueError(
                "Expected difficulty_embedding/difficulty_fusion: none/none or mlp/adaln"
            )
        if self.difficulty_dim <= 0 or (not self.requires_difficulty and self.difficulty_dim != 32):
            raise ValueError("A custom difficulty_dim requires AdaLN and must be positive")
