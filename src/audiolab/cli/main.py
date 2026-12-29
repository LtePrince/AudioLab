"""Small CLI boundary. Import the requested runtime only when the user calls it."""

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

from audiolab.config import DecodeConfig, Recipe
from audiolab.config.evaluation import PROFILES, EvaluationConfig
from audiolab.utils.datasets import default_corpus
from audiolab.utils.log import LogLevel, get_logger, logging_scope

log = get_logger(__name__)


def _decoding(parser):
    group = parser.add_argument_group("generation overrides")
    for field in fields(DecodeConfig):
        options = (
            dict(action=argparse.BooleanOptionalAction)
            if field.type is bool
            else dict(type=field.type)
        )
        group.add_argument("--" + field.name.replace("_", "-"), **options)


def _corpus(cmd):
    cmd.add_argument(
        "--corpus",
        type=Path,
        default=default_corpus(Path("datasets")),
        help="training corpus directory or manifest.json",
    )


def parser():
    root = argparse.ArgumentParser(
        prog="audiolab", description="Train, evaluate and release 4K generators"
    )
    root.add_argument("--home", type=Path, default=Path("var"))
    root.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
    root.add_argument(
        "--log-level",
        type=str.lower,
        choices=list(LogLevel),
        default=LogLevel.INFO,
        help="minimum AudioLab log level on stderr (default: info)",
    )
    cmds = root.add_subparsers(dest="action", required=True)
    tr = cmds.add_parser("train", help="Train or resume a named run")
    _corpus(tr)
    tr.add_argument("--config", type=Path, required=True)
    tr.add_argument("--run", required=True)
    tr.add_argument("--vocabulary", type=Path)
    tr.add_argument("--epochs", type=int)
    parents = tr.add_mutually_exclusive_group()
    parents.add_argument("--init-from")
    parents.add_argument("--encoder-from")
    parents.add_argument("--resume", action="store_true")
    check = cmds.add_parser("inspect", help="Inspect standardized labels and timing constraints")
    _corpus(check)
    check.add_argument("--config", type=Path, default=Path("configs/two-stage.toml"))
    check.add_argument("--vocabulary", type=Path)
    check.add_argument("--verify-audio", action="store_true")
    pred = cmds.add_parser("infer", help="Generate from one recording")
    pred.add_argument("audio", type=Path)
    source = pred.add_mutually_exclusive_group()
    source.add_argument("--model")
    source.add_argument("--snapshot", type=Path)
    pred.add_argument("--output", type=Path, required=True)
    pred.add_argument("--bpm", type=float, default=120.0, help="PGR output clock only")
    pred.add_argument(
        "--difficulty", type=float, help="Target rating for difficulty-conditioned AR checkpoints"
    )
    pred.add_argument("--package", action="store_true")
    _decoding(pred)
    bench = cmds.add_parser("evaluate", help="Run or rescore a complete split")
    bench.add_argument("--model", required=True)
    bench.add_argument(
        "--difficulty", type=float, help="Override reference ratings for conditioned AR evaluation"
    )
    sweep = cmds.add_parser("sweep", help="Compare checkpoints under one protocol")
    sweep.add_argument("--models", nargs="+", required=True)
    sweep.add_argument("--output", type=Path, required=True)
    for command in (bench, sweep):
        _corpus(command)
        command.add_argument("--split", choices=["train", "val", "test"], default="val")
        command.add_argument("--mode", choices=["free", "conditional"], default="free")
        command.add_argument("--cached-only", action="store_true", help="Never run inference")
        protocol = command.add_mutually_exclusive_group()
        protocol.add_argument("--config", type=Path)
        protocol.add_argument("--profile", choices=PROFILES)
    _decoding(bench)
    compare = cmds.add_parser("compare", help="Score two canonical 4K JSON charts")
    compare.add_argument("reference", type=Path)
    compare.add_argument("prediction", type=Path)
    compare.add_argument("--config", type=Path)
    for name in ["models", "runs", "releases"]:
        cmds.add_parser(name)
    for name in ["publish", "default", "archive"]:
        cmds.add_parser(name).add_argument("model")
    serve = cmds.add_parser("serve", help="Local FastAPI backend for Workbench")
    serve.add_argument("--port", type=int, default=18765)
    serve.add_argument("--datasets", type=Path, default=Path("datasets"))
    serve.add_argument("--configs", type=Path, default=Path("configs"))
    return root


def _print(obj):
    print(json.dumps(obj, ensure_ascii=False, allow_nan=False), flush=True)


def _decode(args, base):
    changes = {
        f.name: getattr(args, f.name)
        for f in fields(DecodeConfig)
        if getattr(args, f.name) is not None
    }
    return replace(base, **changes)


def run(args):
    act = args.action
    if act == "serve":
        import uvicorn

        from audiolab.api.app import create_app

        return uvicorn.run(
            create_app(args.home, args.device, datasets=args.datasets, configs=args.configs),
            host="127.0.0.1",
            port=args.port,
            proxy_headers=False,
        )
    if act == "inspect":
        from audiolab.training.data.inspection import inspect_dataset

        return inspect_dataset(
            args.corpus, Recipe.load(args.config), args.vocabulary, args.verify_audio
        )
    if act in {"compare", "evaluate", "sweep"}:
        config = EvaluationConfig.load(args.config) if args.config else EvaluationConfig()
        if profile := getattr(args, "profile", None):
            config = EvaluationConfig.preset(profile)
    if act == "compare":
        from audiolab.evaluation import evaluate
        from audiolab.utils.charts import chart_from_dict

        return evaluate(
            chart_from_dict(json.loads(args.reference.read_bytes())),
            chart_from_dict(json.loads(args.prediction.read_bytes())),
            config=config,
        )
    if act == "infer":
        from audiolab.runtime.exports import export_result
        from audiolab.runtime.predict import Predictor

        if args.snapshot:
            predictor = Predictor.from_file(args.snapshot, args.device)
        else:
            from audiolab.runtime.registry import Registry

            predictor = Predictor(Registry(args.home), args.model, args.device)
        log.info("Generating with model=%s device=%s", predictor.item["id"], args.device)
        return export_result(
            predictor,
            args.audio,
            args.output,
            bpm=args.bpm,
            difficulty=args.difficulty,
            package=args.package,
            decode=_decode(args, predictor.recipe.decode),
        )
    from audiolab.runtime.registry import Registry

    reg = Registry(args.home)
    if act == "train":
        from audiolab.runtime.experiments import train

        recipe = Recipe.load(args.config)
        if args.epochs is not None:
            recipe = replace(recipe, train=replace(recipe.train, epochs=args.epochs))
        log.info(
            "Training run=%s stage=%s device=%s epochs=%d resume=%s",
            args.run,
            recipe.loss.stage,
            args.device,
            recipe.train.epochs,
            args.resume,
        )
        result = train(
            reg,
            args.corpus,
            args.run,
            recipe,
            args.device,
            vocabulary=args.vocabulary,
            resume=args.resume,
            encoder_from=args.encoder_from,
            init_from=args.init_from,
            progress=_print,
        )
        return dict(
            run=result["run"], status=result["status"], model=result["history"][-1]["model_id"]
        )
    if act == "sweep":
        from audiolab.runtime.benchmark import sweep

        summary = sweep(
            reg,
            args.corpus,
            args.models,
            args.device,
            output=args.output,
            config=config,
            cached_only=args.cached_only,
            mode=args.mode,
            panels={args.split: None},
        )
        return dict(
            output=str(args.output), completed=summary["completed"], errors=summary["errors"]
        )
    if act == "evaluate":
        from audiolab.runtime.benchmark import benchmark

        if args.seed is not None:
            config = replace(config, seeds=())

        base = DecodeConfig(**reg.get(args.model)["config"]["decode"])
        report = benchmark(
            reg,
            args.corpus,
            args.model,
            args.device,
            args.split,
            config=config,
            mode=args.mode,
            decode=_decode(args, base),
            difficulty=args.difficulty,
            cached_only=args.cached_only,
        )
        summary = {
            k: report[k]
            for k in (
                "id",
                "profile",
                "protocol_id",
                "split",
                "mode",
                "expected",
                "scored",
                "complete",
                "errors",
                "macro",
                "micro",
                "support",
                "teacher_forcing",
                "seeds",
            )
        }
        if "target_difficulties" in report:
            summary["target_difficulties"] = report["target_difficulties"]
        return summary
    if act == "models":
        return reg.list()
    if act == "runs":
        return reg.runs()
    if act == "releases":
        return reg.releases()
    return reg.change(args.model, act)


def main(argv=None):
    args = parser().parse_args(argv)
    with logging_scope(args.log_level):
        log.debug("Running %s with device=%s home=%s", args.action, args.device, args.home)
        try:
            result = run(args)
            if result is not None:
                _print(result)
            if args.action in {"evaluate", "sweep"} and result["errors"]:
                log.warning("Evaluation incomplete with %d failures", len(result["errors"]))
                return 2
        except (
            ValueError,
            OSError,
            LookupError,
            RuntimeError,
            TypeError,
            FloatingPointError,
        ) as exc:
            log.error("%s: %s", type(exc).__name__, exc, exc_info=args.log_level == LogLevel.DEBUG)
            return 1
        return 0
