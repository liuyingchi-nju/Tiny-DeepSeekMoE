"""Run the frozen-model redundancy probe."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    # TODO(CLI-PROBE): resolve registered checkpoints and r values, then call the
    # public-intervention probe without changing model state.
    raise NotImplementedError("TODO(CLI-PROBE): implement probe command")


if __name__ == "__main__":
    raise SystemExit(main())
