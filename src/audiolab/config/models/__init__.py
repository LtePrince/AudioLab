from .base import BaseModelConfig
from .e2e_ar import EventARConfig
from .two_stage import TwoStageConfig


def model_config(values):
    match values.get("route", "two-stage"):
        case "two-stage":
            return TwoStageConfig(**values)
        case "e2e-AR":
            return EventARConfig(**values)
        case route:
            raise ValueError(f"Unsupported architecture {route!r}")


__all__ = ["BaseModelConfig", "EventARConfig", "TwoStageConfig", "model_config"]
