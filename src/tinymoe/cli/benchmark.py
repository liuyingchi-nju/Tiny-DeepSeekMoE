"""Measure Pilot training throughput and memory."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    # TODO(CLI-BENCHMARK): parse config/device and call the runtime benchmark.
    raise NotImplementedError("TODO(CLI-BENCHMARK): implement benchmark command")


if __name__ == "__main__":
    raise SystemExit(main())
