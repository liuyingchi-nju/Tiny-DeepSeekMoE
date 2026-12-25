"""Lazy command dispatch keeps independent entrypoints usable during integration."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib import import_module


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinymoe")
    parser.add_argument(
        "command",
        choices=(
            "prepare-data",
            "smoke-test",
            "benchmark",
            "train",
            "evaluate",
            "probe",
            "report",
            "verify-run",
        ),
    )
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    module = import_module(f"tinymoe.cli.{args.command.replace('-', '_')}")
    return module.main(args.args)


if __name__ == "__main__":
    raise SystemExit(main())
