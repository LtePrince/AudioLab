"""Create a tiny deterministic raw library for tests."""

import argparse
from pathlib import Path

from audiolab.preprocessing import generate_synthetic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        print(generate_synthetic(args.output, args.seed))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
