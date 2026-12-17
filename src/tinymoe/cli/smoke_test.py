"""Run the short Dense and Full integration smoke checks."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    # TODO(INT-SMOKE): parse the frozen smoke configuration and report pass/fail
    # after assembly, forward, backward, parameter update and routing checks.
    raise NotImplementedError("TODO(INT-SMOKE): implement smoke-test command")


if __name__ == "__main__":
    raise SystemExit(main())
