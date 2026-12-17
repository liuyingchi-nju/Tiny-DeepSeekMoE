"""Aggregate raw results into approved tables and figures."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    # TODO(CLI-REPORT): parse raw result paths and call post-processing functions.
    raise NotImplementedError("TODO(CLI-REPORT): implement reporting command")


if __name__ == "__main__":
    raise SystemExit(main())
