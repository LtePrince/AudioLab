"""Per-request event decoding. The time and action policies use separate controls."""

import math
from collections.abc import Callable
from time import perf_counter

import torch
from torch import Tensor

from audiolab.config import DecodeConfig
from audiolab.model.distributions import GapDistribution
from audiolab.model.e2e_ar import EventAR
from audiolab.model.tokenizer import EventTokenizer
from audiolab.types.charts import Chart, Event, advance_holds
from audiolab.types.evaluation import GenerationTrace
from audiolab.types.models import AudioBatch
from audiolab.utils.datasets import validate_difficulty


def select_time(
    gaps: GapDistribution,
    now: float,
    remaining: float,
    config: DecodeConfig,
    rng: torch.Generator,
) -> float:
    """Advance the clock by a strictly positive gap, starting from BOS at zero."""
    if remaining <= 0:
        raise RuntimeError("No positive interval remains")
    # Inverting a handful of scalars on the CPU avoids dozens of GPU launches per step.
    local = GapDistribution(gaps.logits.cpu(), gaps.location.cpu(), gaps.scale.cpu())
    if config.sample_time:
        local = local.tempered(config.temperature)
        p = torch.rand((), dtype=torch.float64, generator=rng).clamp_min(1e-15)
    else:
        p = torch.tensor(config.quantile, dtype=torch.float64)
    delta = local.icdf(p, torch.tensor(remaining, dtype=torch.float64)).item()
    if not math.isfinite(delta) or now + delta <= now:
        raise RuntimeError("Non-advancing AR time")
    return now + delta


class HoldConstraints:
    """Reachability of the empty hand under this *particular* frozen vocabulary.

    A legal onset may still leave a set of holds for which no release exists.
    Compute the shortest termination path on just 16 four-lane states.
    """

    def __init__(self, tokenizer: EventTokenizer):
        states = [frozenset(i for i in range(4) if bits & (1 << i)) for bits in range(16)]
        transitions = {}
        predecessors = {state: set() for state in states}
        for held in states:
            transitions[held] = []
            for word in tokenizer.vocab.entries:
                try:
                    after = advance_holds(held, word)
                except ValueError:
                    transitions[held].append(None)
                else:
                    transitions[held].append(after)
                    predecessors[after].add(held)
        self.distance = {frozenset(): 0}
        queue = [frozenset()]
        for target in queue:
            for source in predecessors[target]:
                if source not in self.distance:
                    self.distance[source] = self.distance[target] + 1
                    queue.append(source)
        self.costs = {
            # EOS is the last output class and requires an empty hand.
            state: torch.tensor(
                [self.distance.get(next_state, math.inf) for next_state in row]
                + [math.inf if state else 0]
            )
            for state, row in transitions.items()
        }

    def allowed(self, held: frozenset[int], budget: int) -> Tensor:
        mask = self.costs[held] <= budget
        if not mask.any():
            raise RuntimeError(
                "No vocabulary entry can resolve the current Hold state within the remaining budget"
            )
        return mask


def select_event(logits: Tensor, legal: Tensor, config: DecodeConfig, rng: torch.Generator) -> int:
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite event logits")
    scores = logits.masked_fill(~legal, -torch.inf)
    if config.sample:
        probabilities = (scores / config.temperature).softmax(-1)
        return int(torch.multinomial(probabilities, 1, generator=rng))
    return int(scores.argmax())


@torch.inference_mode()
def generate(
    model: EventAR,
    audio: AudioBatch,
    tokenizer: EventTokenizer,
    config: DecodeConfig,
    *,
    difficulty: float | None = None,
    on_finish: Callable[[GenerationTrace], None] | None = None,
) -> Chart:
    """Optionally report how decoding ended, without extra sampling or model calls."""
    if model.training or len(audio.mel) != 1 or model.vocab_size != len(tokenizer):
        raise ValueError("AR expects a single audio recording, eval mode and the bound vocabulary")
    rating = validate_difficulty(difficulty, required=model.config.requires_difficulty)
    target = None if rating is None else audio.mel.new_tensor([rating])
    if on_finish is not None:
        started = perf_counter()
        constrained = forced = 0
        releases = torch.tensor(
            [sum(a.kind == "hold_end" for a in word) for word in tokenizer.vocab.entries] + [0]
        )
    memory = model.encode(audio)
    cache = model.create_cache(memory, config.max_events + 1, difficulty=target)
    # Changing token sampling must not consume any draws from the clock stream.
    token_rng = torch.Generator().manual_seed(config.seed)
    time_rng = torch.Generator().manual_seed(config.seed + 1)
    duration = float(audio.durations[0])
    held = frozenset()
    constraints = HoldConstraints(tokenizer)
    # Reserve distinct physical instants for a possible chain of releases.
    # The external clock rounds to picoseconds, so two picoseconds suffice.
    resolution = max(2e-12, 4 * math.ulp(duration))
    now = 0.0
    events = []
    ids = torch.full((1, 1), model.bos, dtype=torch.long, device=audio.mel.device)
    clock = audio.durations.new_zeros((1, 1))
    while True:
        hidden = model.decode_prefix(memory, ids, clock, audio.durations, cache)
        if now == duration and not held:
            reason = "duration"
            break
        remaining = audio.durations[:, None] - clock
        gaps = model.predict_time(hidden)
        reserve = max(0, constraints.distance[held] - 1) * resolution
        upper = duration - now - reserve
        proposed = select_time(gaps, now, upper, config, time_rng)
        # Keep even a sub-picosecond onset distinct from zero after PGR rounding.
        proposed = min(duration, max(resolution, proposed))
        available = int((duration - proposed + math.ulp(duration)) / resolution)
        budget = min(max(0, config.max_events - len(events) - 1), available)
        clock.fill_(proposed)
        scores = model.score_event(hidden, memory, clock, remaining, cache)[0, 0].float().cpu()
        legal = constraints.allowed(held, budget)
        index = select_event(scores, legal, config, token_rng)
        if on_finish is not None:
            # A blocked raw Top-1 is measurable even when sampling. A release is
            # mandatory only to the extent required by *all* remaining options.
            constrained += int(~legal[scores.argmax()])
            if held:
                forced += int(releases[legal].min())
        if index == tokenizer.eos:
            reason = "eos"
            break
        if len(events) >= config.max_events:
            raise RuntimeError("AR reached max_events before EOS")
        now = proposed
        actions = tokenizer.decode((index,))[0]
        held = advance_holds(held, actions)
        events.append(Event(now, actions))
        ids.fill_(index)

    chart = Chart(duration, tuple(events))
    if on_finish is not None:
        on_finish(
            GenerationTrace(
                termination_reason=reason,
                generated_events=len(events),
                # EOS has no time label. Its prefix ends at the last realized event.
                eos_time=now if reason == "eos" else None,
                constrained_steps=constrained,
                forced_release_count=forced,
                elapsed_seconds=perf_counter() - started,
            )
        )
    return chart
