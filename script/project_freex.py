"""Project original PGR notes to continuous horizontal screen coordinates."""

import argparse
import json
from pathlib import Path

from audiolab.preprocessing import project_freex


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(project_freex(args.sources, args.output)))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
