"""Pilot throughput and memory benchmark interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Measured system facts from a fixed number of non-formal Pilot steps."""

    steps: int
    tokens_per_step: int
    elapsed_seconds: float
    tokens_per_second: float
    peak_allocated_vram_mib: int | None
    overflow_skipped_steps: int


def measure_training_throughput(
    *,
    trainer: Any,
    steps: int,
    warmup_steps: int,
) -> BenchmarkResult:
    """Measure real training steps without treating them as formal results."""
    # TODO(B-BENCHMARK): synchronize device timing, collect memory facts and
    # report skipped steps without altering formal run manifests as completed.
    raise NotImplementedError(
        "TODO(B-BENCHMARK): implement measure_training_throughput"
    )
