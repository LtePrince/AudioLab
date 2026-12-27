"""Write time-scaled 4K variants of the training partition as a new projection source."""

import argparse
from pathlib import Path

from audiolab.corpus import augment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--speed", type=float, required=True)
    args = parser.parse_args()
    try:
        print(augment(args.corpus, args.output, args.speed))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
