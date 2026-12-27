import torch
from torch.nn.utils.rnn import pad_sequence

from audiolab.types.training import OnsetTargets, PlannerBatch, PlannerSample

from .base import ChartCollator


def onset_targets(rows):
    times = pad_sequence(
        [torch.tensor(x.onsets, dtype=torch.float64) for x in rows], batch_first=True
    )
    valid = (
        torch.arange(times.size(1))[None, :] < torch.tensor([len(x.onsets) for x in rows])[:, None]
    )
    return OnsetTargets(times, valid)


class PlannerCollator(ChartCollator[PlannerSample, PlannerBatch]):
    def assemble(self, rows, audio):
        return PlannerBatch(audio, onset_targets(rows))
