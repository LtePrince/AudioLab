import torch
from torch.nn.utils.rnn import pad_sequence

from audiolab.types.training import ActionTargets, ArrangerBatch, ArrangerSample

from .base import ChartCollator


def action_targets(rows, durations):
    def pad(xs):
        return pad_sequence(xs, batch_first=True)

    times = pad([torch.tensor(x.cues, dtype=torch.float64) for x in rows])
    valid = (
        torch.arange(times.size(1))[None, :] < torch.tensor([len(x.cues) for x in rows])[:, None]
    )
    return ActionTargets(
        torch.where(valid, times, durations[:, None]),
        valid,
        pad([x.counts for x in rows]),
        pad([x.lengths for x in rows]),
        pad([x.supervised for x in rows]),
    )


class ArrangerCollator(ChartCollator[ArrangerSample, ArrangerBatch]):
    def assemble(self, rows, audio):
        return ArrangerBatch(audio, action_targets(rows, audio.durations))
