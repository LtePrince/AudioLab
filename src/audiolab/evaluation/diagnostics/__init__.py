"""Optional diagnostics. Import tensor dependencies only at model execution."""

from .audio_ablation import ConditionedExtractor, condition_audio, mask_bounds
from .teacher_forcing import evaluate_teacher, summarize_teacher, supports_teacher

__all__ = [
    "ConditionedExtractor",
    "condition_audio",
    "evaluate_teacher",
    "mask_bounds",
    "summarize_teacher",
    "supports_teacher",
]
