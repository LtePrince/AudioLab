from audiolab.types.training import ArrangerSample, JointBatch

from .arranger import action_targets
from .base import ChartCollator
from .planner import onset_targets


class JointCollator(ChartCollator[ArrangerSample, JointBatch]):
    def assemble(self, rows, audio):
        return JointBatch(audio, onset_targets(rows), action_targets(rows, audio.durations))
