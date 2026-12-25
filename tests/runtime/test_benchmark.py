from types import SimpleNamespace

import pytest
import torch

from tinymoe.runtime.benchmark import measure_training_throughput


class Pilot:
    skipped = 0
    specs = SimpleNamespace(tokens_per_step=8192)
    device = torch.device("cpu")
    step = 0

    def next_batch(self):
        return self.step

    def train_step(self, batch):
        self.step += 1
        self.skipped += int(batch in (0, 3))
        return {"language_loss": 10.0 - batch, "routed_counts_by_layer": [[batch, 1]]}


def test_benchmark_reports_measured_rate_and_marks_pilot_nonformal(monkeypatch):
    monkeypatch.setattr("tinymoe.runtime.benchmark.perf_counter", iter([1.0, 3.0]).__next__)
    trainer = Pilot()
    result = measure_training_throughput(trainer=trainer, steps=4, warmup_steps=2)
    assert (trainer.step, result.steps, result.elapsed_seconds, result.tokens_per_second) == (
        6,
        4,
        2,
        16384,
    )
    assert result.overflow_skipped_steps == 1 and result.peak_allocated_vram_mib is None
    assert (result.train_loss_start, result.train_loss_end, result.last_routed_counts) == (
        8.0,
        5.0,
        [[5, 1]],
    )
    assert not result.formal
    with pytest.raises(ValueError):
        measure_training_throughput(trainer=trainer, steps=0, warmup_steps=2)
