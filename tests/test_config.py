from pathlib import Path

import pytest

from audiolab.config import Recipe


@pytest.mark.parametrize(
    "name",
    [
        "two-stage",
        "e2e-ar",
        "smoke",
        "smoke-ar",
        "training/two-stage/planner",
        "training/two-stage/arranger",
    ],
)
def test_snapshot_roundtrip(name):
    recipe = Recipe.load(Path(__file__).parents[1] / "configs" / f"{name}.toml")
    assert Recipe.from_dict(recipe.as_dict()) == recipe
    assert recipe.model.n_mels == recipe.audio.n_mels


@pytest.mark.parametrize(
    "raw",
    [
        {"encoder": {"n_mels": 12}},
        {"encoder": {"dropout": float("nan")}},
        {"audio": {"hop": True}},
        {"train": {"epochs": False}},
        {"loss": {"stage": "ar"}},
        {"loader": {"workers": -1}},
        {"data": {"unknown": True}},
        {"model": {"route": "old-model"}},
        {"model": {"route": "e2e-AR", "grid_seconds": 0.001}},
        {"loss": {"beat_weight": 0.2}},
        {"audio": {"hop": 5000}},
        {"decode": {"quantile": 1}},
    ],
)
def test_invalid_setting_fails_early(raw):
    with pytest.raises(ValueError):
        Recipe.from_dict(raw)


def test_inheritance_cycle(tmp_path):
    p = tmp_path / "loop.toml"
    p.write_text('extends = "loop.toml"')
    with pytest.raises(ValueError, match="cycle"):
        Recipe.load(p)
