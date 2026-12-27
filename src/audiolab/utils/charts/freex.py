"""FreeX interchange uses continuous positions, with time measured in seconds."""

from dataclasses import asdict
from pathlib import Path

from audiolab.types.charts import FreeXChart
from audiolab.utils.files import write_json


def write_freex(path: Path, chart: FreeXChart) -> None:
    write_json(path, {"format": "audiolab.freex/1", **asdict(chart)}, exclusive=True)
