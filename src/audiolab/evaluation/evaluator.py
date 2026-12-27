"""Compose dimension metrics without loading a model, files or an experiment."""

from dataclasses import dataclass
from math import isfinite

from audiolab.config.evaluation import EvaluationConfig
from audiolab.types.charts import Chart
from audiolab.types.evaluation import EvaluationSample, MetricResult, Row

from .aggregation import aggregate
from .registry import METRICS

_DEFAULT = EvaluationConfig()


@dataclass(frozen=True, slots=True)
class Evaluator:
    config: EvaluationConfig = EvaluationConfig()

    def compute(self, sample: EvaluationSample) -> MetricResult:
        values: Row = {}
        details = {}
        for name in self.config.dimensions:
            result = METRICS[name](sample, self.config)
            for key, value in result.values.items():
                if key in values:
                    raise ValueError(f"Duplicate metric {name}.{key}")
                if value is not None and not isfinite(value):
                    raise ValueError(f"Non-finite metric {name}.{key}")
                values[key] = value
            if result.details:
                details[name] = result.details
        return MetricResult(values, details)


def evaluate(reference: Chart, prediction: Chart, *, config=_DEFAULT) -> Row:
    return Evaluator(config).compute(EvaluationSample(reference, prediction)).values


def compare_songs(references: dict[str, Chart], predictions: dict[str, Chart], *, config=_DEFAULT):
    if not references or references.keys() != predictions.keys():
        raise ValueError("Need predictions for all and only the selected references")
    evaluator = Evaluator(config)
    rows = {
        k: evaluator.compute(EvaluationSample(ref, predictions[k], track_id=k)).values
        for k, ref in references.items()
    }
    return dict(songs=rows, **aggregate(rows))
