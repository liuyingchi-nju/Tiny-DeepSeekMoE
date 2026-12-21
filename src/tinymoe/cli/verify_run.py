"""Verify a formal run and report every detected problem."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from tinymoe.runtime.manifest import verify_run_manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinymoe verify-run")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--matrix", type=Path, default=Path("configs/experiment_matrix.csv"))
    args = parser.parse_args(argv)
    issues = verify_run_manifest(args.manifest, matrix=args.matrix)
    for issue in issues:
        print(issue)
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
