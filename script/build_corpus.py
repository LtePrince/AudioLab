"""Select and split projected 4K charts into a reference-only training corpus."""

import argparse
import json
from pathlib import Path

from audiolab.corpus import CorpusConfig, build_corpus

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/corpus/4k.toml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", nargs="+", type=Path, help="projected 4K directories or manifests"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--splits", type=Path, help="fixed IDs or a previous corpus")
    parser.add_argument("--replace", action="store_true", help="replace a standalone corpus")
    args = parser.parse_args()
    try:
        summary = build_corpus(
            args.sources,
            args.output,
            CorpusConfig.load(args.config),
            splits=args.splits,
            replace=args.replace,
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
