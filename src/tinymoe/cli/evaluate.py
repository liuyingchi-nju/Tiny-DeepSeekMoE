"""Evaluate one completed checkpoint on frozen validation splits."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    # TODO(CLI-EVALUATE): parse run/checkpoint/split options, assemble the
    # checkpoint model and call language-model and routing evaluators.
    raise NotImplementedError("TODO(CLI-EVALUATE): implement evaluation command")


if __name__ == "__main__":
    raise SystemExit(main())
