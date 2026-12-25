"""Non-formal timing of real accumulated steps."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    steps: int
    tokens_per_step: int
    elapsed_seconds: float
    tokens_per_second: float
    peak_allocated_vram_mib: int | None
    overflow_skipped_steps: int
    formal: bool = False
    train_loss_start: float | None = None
    train_loss_end: float | None = None
    last_routed_counts: list | None = None


def measure_training_throughput(*, trainer: Any, steps: int, warmup_steps: int) -> BenchmarkResult:
    if steps <= 0 or warmup_steps < 0:
        raise ValueError("Expected positive steps and nonnegative warmup_steps")
    device = trainer.device
    for _ in range(warmup_steps):
        trainer.train_step(trainer.next_batch())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    skipped = trainer.skipped
    start = perf_counter()
    for i in range(steps):
        facts = trainer.train_step(trainer.next_batch())
        if i == 0:
            first = facts
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) // 2**20 if device.type == "cuda" else None
    tokens = trainer.specs.tokens_per_step
    return BenchmarkResult(
        steps,
        tokens,
        elapsed,
        steps * tokens / elapsed,
        peak,
        trainer.skipped - skipped,
        train_loss_start=first["language_loss"],
        train_loss_end=facts["language_loss"],
        last_routed_counts=facts["routed_counts_by_layer"],
    )
