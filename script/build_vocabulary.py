"""Fit token IDs on the training partition and audit coverage across splits."""

import argparse
import json
from pathlib import Path

from audiolab.corpus import VocabularySettings, build_vocabulary

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/corpus/vocabulary.toml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        summary = build_vocabulary(args.corpus, args.output, VocabularySettings.load(args.config))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
