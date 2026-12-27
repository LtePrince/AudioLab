"""An explicit catalogue. Each dimension is a pure sample-to-result function."""

from collections.abc import Callable
from types import MappingProxyType

from audiolab.config.evaluation import EvaluationConfig
from audiolab.types.evaluation import EvaluationSample, MetricResult

from .metrics import arrangement, audio, completeness, rhythm, stability

type Metric = Callable[[EvaluationSample, EvaluationConfig], MetricResult]

METRICS: MappingProxyType[str, Metric] = MappingProxyType(
    {
        "audio": audio.compute,
        "rhythm": rhythm.compute,
        "arrangement": arrangement.compute,
        "stability": stability.compute,
        "completeness": completeness.compute,
    }
)
METRICS_VERSION = "4k-v2"
