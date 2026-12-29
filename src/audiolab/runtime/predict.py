"""Inference consumes a recording and a frozen snapshot, with no training imports."""

from pathlib import Path

import torch

from audiolab.model.frontend import LogMelExtractor, batch_audio
from audiolab.model.tokenizer import EventTokenizer
from audiolab.runtime.device import device_for, to_device
from audiolab.utils.datasets import validate_difficulty

from . import checkpoints


class Predictor:
    def __init__(self, reg, model_id=None, device="cpu"):
        self.item = reg.get(model_id)
        self.device = device_for(device)
        self._bind(*checkpoints.restore(reg, self.item["id"], self.device))

    @classmethod
    def from_file(cls, path: Path, device="cpu", *, expected_hash=None):
        self = cls.__new__(cls)
        self.device = device_for(device)
        self.item, model, recipe, vocab = checkpoints.restore_file(
            path, self.device, expected_hash=expected_hash
        )
        self._bind(model, recipe, vocab)
        return self

    def _bind(self, model, recipe, vocab):
        self.model = model
        self.recipe = recipe
        self.tokenizer = EventTokenizer(vocab) if vocab else None
        self.extractor = LogMelExtractor(recipe.audio)

    def audio(self, path):
        features = self.extractor.from_path(Path(path))
        return to_device(batch_audio([features]), self.device)

    @torch.inference_mode()
    def onsets(self, path, decode=None):
        if self.tokenizer is not None:
            raise ValueError("Only two-stage models have a planner")
        from audiolab.inference.two_stage import predict_onsets

        return predict_onsets(self.model, self.audio(path), decode or self.recipe.decode)

    @torch.inference_mode()
    def __call__(self, path, decode=None, *, onsets=None, difficulty: float | None = None):
        # Reject inconsistent requests before opening the recording.
        difficulty = validate_difficulty(
            difficulty,
            required=self.tokenizer is not None and self.recipe.model.requires_difficulty,
        )
        if self.item["stage"] == "planner":
            raise ValueError("Use onsets() for a planner snapshot")
        settings = decode or self.recipe.decode
        if self.tokenizer is not None:
            if onsets is not None:
                raise ValueError("AR does not take planner cues")
            from audiolab.inference.e2e_ar import generate

            return generate(
                self.model, self.audio(path), self.tokenizer, settings, difficulty=difficulty
            )
        from audiolab.inference.two_stage import generate

        return generate(self.model, self.audio(path), settings, onsets=onsets)
