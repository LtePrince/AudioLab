"""Run paired observations on a frozen cohort. Model loading is lazy."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import cache

from audiolab.config import DecodeConfig
from audiolab.config.evaluation import EvaluationConfig
from audiolab.evaluation import METRICS_VERSION, Evaluator, aggregate, evaluate_onsets
from audiolab.evaluation.aggregation import by_difficulty, combine_seeds
from audiolab.evaluation.diagnostics import evaluate_teacher, summarize_teacher, supports_teacher
from audiolab.evaluation.reporting import write_csv, write_report
from audiolab.inference import GENERATION_VERSION
from audiolab.types.charts import onset_times
from audiolab.types.datasets import Track
from audiolab.types.evaluation import (
    BenchmarkReport,
    EvaluationProtocol,
    EvaluationSample,
    SeedResult,
)
from audiolab.utils.datasets import open_index, read_chart, validate_difficulty, verify_audio
from audiolab.utils.files import digest, ensure_space

from ..lineage import check_split
from ..predict import Predictor
from ..registry import now, requires_difficulty
from .cache import ABLATION_VERSION, TEACHER_VERSION, BenchmarkCache, intervention
from .generation import generate

_FAILURE = (ValueError, RuntimeError, OSError, LookupError, TypeError, ArithmeticError)


def _selection(split_tracks, selection):
    if selection is None:
        return split_tracks
    ids = set(selection)
    tracks = tuple(t for t in split_tracks if t.id in ids)
    if not tracks or len(tracks) != len(selection) or len(ids) != len(selection):
        raise ValueError("Select unique tracks from exactly one split")
    return tracks


def _other(track, tracks):
    """Pick a reproducible, disjoint recording independent of checkpoint and seed."""
    candidates = [
        t
        for t in tracks
        if t.id != track.id and t.recording != track.recording and t.audio_hash != track.audio_hash
    ]
    if not candidates:
        raise ValueError("No different recording in this split for mismatched audio")
    return min(candidates, key=lambda t: digest([track.id, t.id]))


@dataclass(frozen=True, slots=True)
class _Session:
    """One checkpoint and one protocol, sharing a lazy predictor across tracks."""

    protocol: EvaluationProtocol
    config: EvaluationConfig
    decode: DecodeConfig
    store: BenchmarkCache
    predictor: Callable[[], Predictor]
    split_tracks: tuple[Track, ...]

    def control(self, track, name, other):
        key = intervention(name, self.config, other)
        if self.protocol.target_difficulties is not None:
            key["target_difficulty"] = self.protocol.target_difficulties[track.id]
        return key

    def observe(self, track):
        verify_audio(track)
        ref = read_chart(track)
        names = (
            self.config.conditions if track.id in self.protocol.audio_selection else ("matched",)
        )
        conditions = dict.fromkeys(names)
        if "mismatched" in conditions:
            other = _other(track, self.split_tracks)
            verify_audio(other)
            conditions["mismatched"] = other
        teachers = {}
        if self.protocol.teacher_selection:
            for name, other in conditions.items():
                teachers[name] = self.store.teacher(
                    track,
                    self.control(track, name, other),
                    lambda name=name, other=other: evaluate_teacher(
                        self.predictor(), track, condition=name, other=other, config=self.config
                    ),
                )
        return ref, conditions, teachers

    def score(self, track, ref, conditions, teachers, seed):
        config, protocol = self.config, self.protocol
        decode = replace(self.decode, seed=seed)
        outputs, traces = {}, {}
        cues = onset_times(ref) if protocol.mode == "conditional" else None
        for name, other in conditions.items():
            output, trace = self.store.prediction(
                track,
                protocol.mode,
                decode,
                self.control(track, name, other),
                lambda name=name, other=other: generate(
                    self.predictor(),
                    track,
                    decode,
                    onsets=cues,
                    condition=name,
                    other=other,
                    config=config,
                ),
            )
            outputs[name] = output
            if trace:
                traces[name] = trace
        pred = outputs.pop("matched")
        if protocol.task == "onsets":
            row = evaluate_onsets(
                onset_times(ref), pred, duration=ref.duration, config=config, track_id=track.id
            )
            return row, {}
        sample = EvaluationSample(
            ref,
            pred,
            track_id=track.id,
            trace=traces.get("matched"),
            controls=outputs,
            teacher=teachers,
        )
        result = Evaluator(config).compute(sample)
        return result.values, {
            **result.details,
            "traces": {name: asdict(trace) for name, trace in traces.items()},
        }

    def run(self, observed):
        seeds = self.protocol.seeds
        selected = set(self.protocol.selection)
        rows = {seed: {} for seed in seeds}
        details = {seed: {} for seed in seeds}
        failures = {seed: {} for seed in seeds}
        teacher_rows, replacements, errors = {}, {}, {}
        for track in observed:
            tid = track.id
            try:
                ref, conditions, teachers = self.observe(track)
                if "mismatched" in conditions:
                    replacements[tid] = conditions["mismatched"].id
                for name, raw in teachers.items():
                    teacher_rows.setdefault(name, {})[tid] = raw
            except _FAILURE as exc:
                errors[tid] = str(exc)
                if tid in selected:
                    for seed in seeds:
                        failures[seed][tid] = str(exc)
                continue
            if tid in selected:
                for seed in seeds:
                    try:
                        rows[seed][tid], details[seed][tid] = self.score(
                            track, ref, conditions, teachers, seed
                        )
                    except _FAILURE as exc:
                        failures[seed][tid] = str(exc)
                        errors[tid] = f"seed {seed}: {exc}"
        seed_results = {
            str(s): _seed_result(rows[s], details[s], failures[s], len(selected)) for s in seeds
        }
        return seed_results, teacher_rows, replacements, errors


def _seed_result(rows, details, errors, expected) -> SeedResult:
    complete = not errors and len(rows) == expected
    totals = aggregate(rows) if complete else dict(macro={}, micro={}, support={})
    return dict(
        tracks=rows,
        details=details,
        errors=errors,
        scored=len(rows),
        complete=complete,
        expected=expected,
        **totals,
    )


def benchmark(
    reg,
    manifest,
    model_id,
    device="cpu",
    split="val",
    *,
    config=None,
    decode=None,
    mode="free",
    selection=None,
    teacher_full_split=False,
    cached_only=False,
    difficulty: float | None = None,
) -> BenchmarkReport:
    """Condition on each reference difficulty or override it for a controlled experiment."""
    if mode not in {"free", "conditional"}:
        raise ValueError("Invalid evaluation mode")
    corpus = open_index(manifest)
    split_tracks = corpus.subset(split)
    if not split_tracks:
        raise ValueError(f"No {split} recordings to evaluate")
    tracks = _selection(split_tracks, selection)
    item = reg.get(model_id)
    planner = item["stage"] == "planner"
    if mode == "conditional" and item["stage"] not in {"joint", "arranger"}:
        raise ValueError("Conditional assessment requires a trained arranger")
    if split != "train":
        check_split(reg, model_id, split_tracks)
    config = config or EvaluationConfig()
    if planner and not {"rhythm", "completeness"}.intersection(config.dimensions):
        raise ValueError("Planner assessment requires rhythm or completeness")
    decode = decode or DecodeConfig(**item["config"]["decode"])
    seeds = config.seeds or (decode.seed,)
    decode = replace(decode, seed=seeds[0])
    selected = tuple(t.id for t in tracks)
    paired = ()
    if not planner and len(config.conditions) > 1:
        paired = tuple(sorted(selected, key=digest)[: config.audio_limit])
    teacher = config.teacher_forcing and supports_teacher(item["stage"])
    observed = split_tracks if teacher and teacher_full_split else tracks
    conditioned = requires_difficulty(item)
    targets = None
    if difficulty is not None:
        difficulty = validate_difficulty(difficulty, required=conditioned)
        # The substituted tracks drive both teacher forcing and generation. Keep the
        # original split intact for audio controls and reference difficulty bands.
        observed = tuple(replace(track, difficulty=difficulty) for track in observed)
        targets = {track.id: difficulty for track in observed}
    elif conditioned:
        targets = {}
        for track in observed:
            try:
                targets[track.id] = validate_difficulty(track.difficulty, required=True)
            except ValueError as exc:
                raise ValueError(f"{track.id}: {exc}") from exc
    protocol = EvaluationProtocol(
        metrics_version=METRICS_VERSION,
        generation_version=GENERATION_VERSION,
        dataset=corpus.fingerprint,
        mode=mode,
        split=split,
        task="onsets" if planner else "chart",
        evaluation=config.as_dict(),
        decode=asdict(decode),
        seeds=seeds,
        selection=selected,
        audio_selection=paired,
        teacher_selection=tuple(t.id for t in observed) if teacher else (),
        teacher_version=TEACHER_VERSION if teacher else None,
        ablation_version=ABLATION_VERSION if paired else None,
        target_difficulties=targets,
    )
    root = reg.folder(item["run"]) / "evaluation"
    ensure_space(root)
    store = BenchmarkCache(root, item["id"], item["sha256"], corpus.fingerprint, split, cached_only)

    @cache
    def predictor():
        return Predictor(reg, item["id"], device)

    session = _Session(protocol, config, decode, store, predictor, split_tracks)
    seed_results, teacher_rows, replacements, errors = session.run(observed)
    # Keep overrides out of the registry's official validation-score lookup.
    output = root if difficulty is None else root / "difficulty-overrides"
    return _report(session, tracks, seed_results, teacher_rows, replacements, errors, output)


def _report(
    session, tracks, seed_results, teacher_rows, replacements, errors, output
) -> BenchmarkReport:
    store, protocol = session.store, session.protocol
    totals = combine_seeds(seed_results)
    difficulties = {t.id: t.difficulty for t in tracks}
    if errors:
        totals.update(macro={}, micro={}, support={}, stability={})
    settings = protocol.as_dict()
    identity = dict(id=store.model_id, sha256=store.sha256, protocol_id=digest(settings))
    name = f"{store.model_id}-{protocol.split}-{protocol.dataset}-{digest(identity)[:16]}"
    # A failed retry must not overwrite a complete report.
    if errors:
        name += "-incomplete"
    summary = {k: summarize_teacher(v) for k, v in teacher_rows.items()} if not errors else {}
    paired = protocol.audio_selection
    if paired and summary and len(paired) < len(protocol.teacher_selection):
        summary["paired_matched"] = summarize_teacher(
            {tid: teacher_rows["matched"][tid] for tid in paired}
        )
    report = dict(
        **identity,
        **settings,
        profile=session.config.profile,
        created=now(),
        full_split=len(tracks) == len(session.split_tracks),
        complete=not errors,
        expected=len(tracks),
        scored=len(totals["tracks"]),
        errors=errors,
        seed_results=seed_results,
        teacher_forcing=summary,
        teacher_tracks=teacher_rows,
        mismatched_tracks=replacements,
        difficulties=difficulties,
        by_difficulty=by_difficulty(totals["tracks"], difficulties, seed_results=seed_results)
        if not errors
        else {},
        **totals,
    )
    write_csv(output / f"{name}.csv", report)
    write_report(output / f"{name}.json", report)
    return report
