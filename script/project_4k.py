"""Project a single Phigros chart or a collection to four-lane PGR v3."""

import argparse
import json
from pathlib import Path

from audiolab.preprocessing import ProjectionSettings, export_one, project_4k

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/preprocessing/4k.toml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+", help="raw manifests or directories")
    parser.add_argument("output", type=Path, help="PGR file or projection directory")
    parser.add_argument("--mode", choices=("single", "batch"), default="single")
    parser.add_argument("--id", help="track ID for single mode")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="projection TOML")
    parser.add_argument("--bpm", type=float, help="override the output clock in BPM")
    parser.add_argument("--replace", action="store_true", help="replace an existing projection")
    args = parser.parse_args()

    if args.mode == "single":
        if len(args.sources) != 1 or not args.id:
            parser.error("single mode requires one source and --id")
        if args.replace:
            parser.error("--replace requires --mode batch")
    elif args.id is not None:
        parser.error("--id requires --mode single")

    try:
        settings = ProjectionSettings.load(args.config)
        if args.mode == "single":
            export_one(args.sources[0], args.id, args.output, settings, bpm=args.bpm)
            print(args.output)
        else:
            summary = project_4k(
                args.sources, args.output, settings, bpm=args.bpm, replace=args.replace
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
