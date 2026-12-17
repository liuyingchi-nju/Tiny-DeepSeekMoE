"""Top-level command dispatcher."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch data, smoke, benchmark, training, evaluation and reporting commands."""
    # TODO(INT-CLI): parse the subcommand and delegate without embedding logic here.
    raise NotImplementedError("TODO(INT-CLI): implement command dispatch")
