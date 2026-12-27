"""Write a raw manifest for each selected song collection."""

import argparse
from pathlib import Path

from audiolab.preprocessing import index_collection
from audiolab.utils.datasets import raw_collection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = [raw_collection(Path("datasets"), name) for name in ("phigros", "outsources")]
    parser.add_argument(
        "roots", type=Path, nargs="*", default=defaults, help="collection directories"
    )
    parser.add_argument("--replace", action="store_true", help="replace existing manifests")
    args = parser.parse_args()

    for root in args.roots:
        try:
            print(index_collection(root, replace=args.replace))
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{root}: {exc}\n")


if __name__ == "__main__":
    main()
