"""Export to a new output directory only after the complete result is ready."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from audiolab.types.charts import to_notes
from audiolab.utils.charts import chart_to_dict, encode_pgr_v3
from audiolab.utils.files import ensure_space, file_hash, write_json

from .phira import write_phira


def export_result(
    predictor,
    audio: Path,
    out: Path,
    *,
    bpm=120.0,
    package=False,
    decode=None,
    difficulty: float | None = None,
) -> dict:
    audio, out = Path(audio), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    planner = predictor.item["stage"] == "planner"
    if planner and package:
        raise ValueError("An onset list cannot be packaged as a chart")
    if planner and difficulty is not None:
        raise ValueError("An onset planner does not accept difficulty")
    ensure_space(out.parent)
    out.parent.mkdir(parents=True, exist_ok=True)
    config = decode or predictor.recipe.decode
    info = dict(
        model=predictor.item["id"],
        sha256=predictor.item["sha256"],
        audio_sha256=file_hash(audio),
        decode=asdict(config),
        stage=predictor.item["stage"],
    )
    with TemporaryDirectory(dir=out.parent, prefix=".export-") as tmp:
        folder = Path(tmp)
        if planner:
            times = predictor.onsets(audio, config)
            write_json(folder / "onsets.json", times)
            info.update(onsets=len(times))
        else:
            chart = predictor(audio, config, difficulty=difficulty)
            if difficulty is not None:
                info["difficulty"] = difficulty
            write_json(folder / "result.json", chart_to_dict(chart))
            write_json(folder / "chart.json", encode_pgr_v3(chart, bpm))
            info.update(
                bpm=bpm,
                events=len(chart.events),
                duration=chart.duration,
                note_count=len(to_notes(chart)),
            )
            if package:
                write_phira(
                    folder / "chart.phira.zip", chart, audio, bpm=bpm, difficulty=difficulty
                )
        write_json(folder / "metadata.json", info)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        folder.rename(out)
    return info
