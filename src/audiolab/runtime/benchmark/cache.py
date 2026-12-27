"""Store predictions and teacher statistics separately from scoring settings."""

from dataclasses import asdict, dataclass
from pathlib import Path

from audiolab.inference import GENERATION_VERSION
from audiolab.types.charts import Chart
from audiolab.types.evaluation import GenerationTrace
from audiolab.utils.charts import chart_from_dict, chart_to_dict
from audiolab.utils.files import digest, read_object, write_json

TEACHER_VERSION = 1
ABLATION_VERSION = 1


def intervention(condition, config, other=None):
    """Only settings that change this waveform participate in its cache key."""
    if condition == "matched":
        return {}
    key = dict(condition=condition, ablation_version=ABLATION_VERSION)
    if condition == "shifted":
        key["seconds"] = config.audio_shift_seconds
    elif condition == "masked":
        key["fraction"] = config.mask_fraction
    elif condition == "mismatched":
        key.update(other=other.id, other_hash=other.audio_hash)
    elif condition != "silence":
        raise ValueError(f"Unknown condition {condition}")
    return key


@dataclass(frozen=True, slots=True)
class BenchmarkCache:
    root: Path
    model_id: str
    sha256: str
    dataset: str
    split: str
    cached_only: bool = False

    def _entry(self, group, key, track, produce):
        identity = dict(
            id=self.model_id, sha256=self.sha256, dataset=self.dataset, split=self.split, **key
        )
        folder = digest(identity)
        path = self.root / group / folder / (digest(track.id) + ".json")
        if path.is_file():
            content = read_object(path)
            if (
                content.pop("checksum", None) != digest(content)
                or content.get("track") != track.id
                or content.get("identity", folder) != folder
            ):
                raise ValueError(f"Changed cached {group} for {track.id}")
            return content
        if self.cached_only:
            raise FileNotFoundError(
                f"Missing {group} cache for {track.id} ({key.get('condition', 'matched')})"
            )
        content = dict(track=track.id, identity=folder, **produce())
        write_json(path, dict(**content, checksum=digest(content)))
        return content

    def prediction(self, track, mode, decode, control, generate):
        key = dict(
            generation_version=GENERATION_VERSION, mode=mode, decode=asdict(decode), **control
        )

        def produce():
            output, trace = generate()
            return dict(
                prediction=chart_to_dict(output) if isinstance(output, Chart) else list(output),
                trace=asdict(trace) if trace is not None else None,
            )

        content = self._entry("predictions", key, track, produce)
        result = content["prediction"]
        chart = tuple(result) if isinstance(result, list) else chart_from_dict(result)
        trace = content.get("trace")
        return chart, GenerationTrace(**trace) if trace else None

    def teacher(self, track, control, compute):
        key = dict(teacher_version=TEACHER_VERSION, **control)
        return self._entry("teacher", key, track, lambda: dict(statistics=compute()))["statistics"]
