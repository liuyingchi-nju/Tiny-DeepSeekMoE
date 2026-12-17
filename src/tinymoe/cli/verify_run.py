"""Check that a recorded run is complete and traceable."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    # TODO(CLI-VERIFY): check manifest hashes, required artifacts and budget facts.
    raise NotImplementedError("TODO(CLI-VERIFY): implement run verification command")


if __name__ == "__main__":
    raise SystemExit(main())
