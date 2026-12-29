"""Run paired decoding through the production decoders with a fixed clock and seed."""

from typing import TYPE_CHECKING

from audiolab.config import DecodeConfig
from audiolab.config.evaluation import EvaluationConfig
from audiolab.evaluation.diagnostics import ConditionedExtractor
from audiolab.types.charts import Chart
from audiolab.types.datasets import Track
from audiolab.types.evaluation import GenerationTrace

if TYPE_CHECKING:
    from audiolab.runtime.predict import Predictor


def generate(
    predictor: "Predictor",
    track: Track,
    decode: DecodeConfig,
    *,
    onsets: tuple[float, ...] | None = None,
    condition: str = "matched",
    other: Track | None = None,
    config: EvaluationConfig,
) -> tuple[Chart | tuple[float, ...], GenerationTrace | None]:
    """Only an AR decoder emits an EOS trace. Keep the other routes unannotated."""
    import torch

    from audiolab.inference import e2e_ar, two_stage
    from audiolab.model.frontend import batch_audio
    from audiolab.runtime.device import to_device

    stage = predictor.item["stage"]
    if onsets is not None and stage not in {"arranger", "joint"}:
        raise ValueError("Conditional generation requires an arranger")
    extractor = ConditionedExtractor(predictor.extractor, track, config, condition, other)
    with torch.inference_mode():
        audio = to_device(batch_audio([extractor.features()]), predictor.device)
        if stage == "planner":
            return two_stage.predict_onsets(predictor.model, audio, decode), None
        if stage == "ar":
            traces = []
            conditioned = predictor.recipe.model.requires_difficulty
            chart = e2e_ar.generate(
                predictor.model,
                audio,
                predictor.tokenizer,
                decode,
                difficulty=track.difficulty if conditioned else None,
                on_finish=traces.append,
            )
            return chart, traces[0]
        return two_stage.generate(predictor.model, audio, decode, onsets=onsets), None
