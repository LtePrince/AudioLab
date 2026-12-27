from audiolab.types.charts import onset_times
from audiolab.types.training import PlannerSample

from .base import BaseDataset


class PlannerDataset(BaseDataset[PlannerSample]):
    def __getitem__(self, index):
        _, audio, chart = self._pair(index)
        return PlannerSample(audio, onset_times(chart))
