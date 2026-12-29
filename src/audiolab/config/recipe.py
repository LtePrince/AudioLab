"""Resolve a training recipe once. Never reopen experiment TOML during inference."""

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .audio import AudioConfig
from .encoder import EncoderConfig
from .inference import DecodeConfig
from .models import BaseModelConfig, EventARConfig, TwoStageConfig, model_config
from .training import LoaderConfig, LossConfig, TrainConfig


def _resolve(path: Path, visited=()):
    path = path.resolve(strict=True)
    if path in visited:
        raise ValueError(f"Recipe inheritance cycle at {path}")
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    parent = data.pop("extends", None)
    result = {}
    if parent is not None:
        if not isinstance(parent, str) or not parent or Path(parent).is_absolute():
            raise ValueError("extends must be a relative filename")
        result = _resolve(path.parent / parent, (*visited, path))
    for section, values in data.items():
        if not isinstance(values, dict):
            raise ValueError(f"Expected a table in {path}: {section}")
        result.setdefault(section, {}).update(values)
    return result


@dataclass(frozen=True)
class Recipe:
    model: BaseModelConfig = TwoStageConfig()
    audio: AudioConfig = AudioConfig()
    loader: LoaderConfig = LoaderConfig()
    train: TrainConfig = TrainConfig()
    loss: LossConfig = LossConfig()
    decode: DecodeConfig = DecodeConfig()

    def __post_init__(self):
        if any(not isinstance(getattr(self, f.name), f.type) for f in fields(self)):
            raise ValueError("Recipe sections must be typed settings")
        if self.audio.n_mels != self.model.n_mels:
            raise ValueError("Input width must agree with Mel settings")
        if isinstance(self.model, EventARConfig) != (self.loss.stage == "ar"):
            raise ValueError("Model route and loss stage do not agree")
        if self.loss.stage != "ar" and (self.loss.history_noise or self.loss.skip_weight):
            raise ValueError("History noise and gap penalties require AR")

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict) or not all(isinstance(v, dict) for v in values.values()):
            raise ValueError("Expected settings tables")
        unknown = values.keys() - {"encoder", "model", "audio", "train", "loss", "decode", "loader"}
        if unknown:
            raise ValueError(f"Unknown sections: {sorted(unknown)}")
        try:
            audio = AudioConfig(**values.get("audio", {}))
            enc = values.get("encoder", {})
            if enc.keys() - {f.name for f in fields(EncoderConfig)}:
                raise ValueError("Unexpected encoder field")
            args = values.get("model", {}).copy()
            if args.keys() & enc.keys():
                raise ValueError("Duplicate encoder setting")
            args.update(enc)
            args.setdefault("n_mels", audio.n_mels)
            model = model_config(args)
            loss = values.get("loss", {}).copy()
            if isinstance(model, EventARConfig):
                loss.setdefault("stage", "ar")
            return cls(
                model,
                audio,
                LoaderConfig(**values.get("loader", {})),
                TrainConfig(**values.get("train", {})),
                LossConfig(**loss),
                DecodeConfig(**values.get("decode", {})),
            )
        except TypeError as exc:
            raise ValueError(f"Check recipe fields: {exc}") from exc

    @classmethod
    def load(cls, path):
        return cls.from_dict(_resolve(Path(path)))

    def as_dict(self):
        # Keep the serialized model self contained; verify width when reading.
        values = asdict(self)
        if isinstance(self.model, EventARConfig) and not self.model.requires_difficulty:
            # The serialized model is part of the architecture ID of existing runs.
            for key in ("difficulty_embedding", "difficulty_fusion", "difficulty_dim"):
                del values["model"][key]
        return values
