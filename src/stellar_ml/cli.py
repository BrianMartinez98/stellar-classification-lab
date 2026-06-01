"""Command line interface for the Stellar Classification Lab."""

from __future__ import annotations

import argparse
from pathlib import Path

from stellar_ml.data import DEFAULT_DATA_PATH, save_default_catalog


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stellar Classification Lab CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate-data", help="Generate the synthetic stellar catalog")
    generate.add_argument("--output", type=Path, default=DEFAULT_DATA_PATH)
    generate.add_argument("--n-samples", type=int, default=1400)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-data":
        path = save_default_catalog(path=args.output, n_samples=args.n_samples)
        print(f"Generated catalog: {path}")


if __name__ == "__main__":
    main()
