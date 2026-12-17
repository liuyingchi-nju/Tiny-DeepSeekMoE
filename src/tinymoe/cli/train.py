"""Run one registered formal experiment."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    # TODO(CLI-TRAIN): resolve run_id/config/seed/checkpoint options, enforce the
    # registry and delegate execution to Trainer.
    raise NotImplementedError("TODO(CLI-TRAIN): implement training command")


if __name__ == "__main__":
    raise SystemExit(main())
