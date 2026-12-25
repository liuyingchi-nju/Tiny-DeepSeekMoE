"""Single-device, fixed-token training on pre-shifted dataset windows."""

from __future__ import annotations

import csv
import json
import math
import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, default_collate

from tinymoe.runtime.checkpoint import CheckpointMetadata, load_checkpoint, save_checkpoint
from tinymoe.runtime.config import ExperimentSpecs


@dataclass(frozen=True, slots=True)
class TrainingRunResult:
    run_id: str
    status: str
    completed_steps: int
    consumed_tokens: int
    final_checkpoint: Path
    metrics_path: Path


def _loss(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())


class Trainer:
    """An attempted step consumes one batch even if AMP skips its update."""

    def __init__(
        self,
        *,
        model: nn.Module,
        dataset: Dataset[Any],
        specs: ExperimentSpecs,
        run_id: str,
        seed: int,
        output_dir: Path,
        validation_dataset: Dataset[Any] | None = None,
        git_commit: str = "",
        data_fingerprint: str = "",
        monitor_start: int = 0,
    ) -> None:
        self.model, self.dataset, self.specs = model, dataset, specs
        self.run_id, self.seed, self.output_dir = run_id, seed, output_dir
        self.validation_dataset, self.monitor_start = validation_dataset, monitor_start
        self.identity = dict(
            run_id=run_id,
            config_fingerprint=specs.config_fingerprint,
            git_commit=git_commit,
            data_fingerprint=data_fingerprint,
        )
        self.device = next(model.parameters()).device
        t = specs.training
        self.batch_size = t.micro_batch_size * t.gradient_accumulation_steps
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=t.learning_rate, betas=t.betas, weight_decay=t.weight_decay
        )
        self.amp = self.device.type == "cuda" and t.precision == "fp16_amp_with_grad_scaler"
        if hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        else:  # PyTorch 2.1
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        self.step = self.skipped = 0
        self.best_loss = math.inf
        self.elapsed = 0.0
        self.peak_allocated = self.peak_reserved = None
        self.metrics_path = output_dir / "training_metrics.csv"

    @property
    def tokens_seen(self):
        return self.step * self.specs.tokens_per_step

    def next_batch(self):
        start = self.step * self.batch_size
        if start + self.batch_size > len(self.dataset):
            raise ValueError("Training stream exhausted before the token budget")
        return default_collate([self.dataset[i] for i in range(start, start + self.batch_size)])

    def _learning_rate(self):
        t = self.specs.training
        n = self.step + 1
        if n <= t.warmup_steps:
            return t.learning_rate * n / t.warmup_steps
        progress = (n - t.warmup_steps) / (t.planned_steps - t.warmup_steps)
        cosine = (1 + math.cos(math.pi * progress)) / 2
        return t.learning_rate * (t.minimum_lr_ratio + (1 - t.minimum_lr_ratio) * cosine)

    def train_step(self, batch: tuple[Any, Any]) -> dict[str, Any]:
        """Split one effective batch into equal microbatches before the update."""
        t = self.specs.training
        if self.step >= t.planned_steps:
            raise ValueError("Training budget exhausted")
        x, y = batch
        if x.shape != (self.batch_size, self.specs.model.context_length) or y.shape != x.shape:
            raise ValueError("Expected complete, aligned input and target windows")
        self.model.train()
        lr = self._learning_rate()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        language = torch.zeros((), device=self.device)
        layers = None
        counts = []
        for inputs, targets in zip(x.split(t.micro_batch_size), y.split(t.micro_batch_size)):
            amp_context = (
                torch.autocast("cuda", dtype=torch.float16)
                if self.amp
                else nullcontext()
            )
            with amp_context:
                result = self.model(inputs.to(self.device))
                ce = _loss(result.logits, targets.to(self.device))
                aux = torch.stack(result.auxiliary_losses).float() if result.auxiliary_losses else None
                loss = ce if aux is None else ce + aux.mean()
            self.scaler.scale(loss / t.gradient_accumulation_steps).backward()
            language += ce.detach() / t.gradient_accumulation_steps
            if aux is not None:
                if layers is None:
                    layers = torch.zeros_like(aux)
                layers += aux.detach() / t.gradient_accumulation_steps
            for i, trace in enumerate(result.routing_traces):
                if trace is not None:
                    if not counts:
                        counts = [
                            torch.zeros_like(trace.probabilities[0]) for _ in result.routing_traces
                        ]
                    indices = trace.selected_indices.flatten()
                    counts[i].scatter_add_(0, indices, torch.ones_like(indices, dtype=torch.float32))
            del result, loss, ce, aux
        self.scaler.unscale_(self.optimizer)
        norm = nn.utils.clip_grad_norm_(
            self.model.parameters(),
            t.gradient_clip_norm,
            error_if_nonfinite=not self.scaler.is_enabled(),
        )
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        skipped = self.scaler.get_scale() < scale
        self.skipped += int(skipped)
        self.step += 1
        if self.device.type == "cuda":
            self.peak_allocated = max(
                self.peak_allocated or 0, torch.cuda.max_memory_allocated(self.device) // 2**20
            )
            self.peak_reserved = max(
                self.peak_reserved or 0, torch.cuda.max_memory_reserved(self.device) // 2**20
            )
        return dict(
            language_loss=language.item(),
            balance_loss_mean=layers.mean().item() if layers is not None else 0.0,
            balance_loss_by_layer_json=json.dumps(layers.tolist() if layers is not None else []),
            learning_rate=lr,
            grad_norm=norm.item(),
            grad_scale=scale,
            overflow_skipped=int(skipped),
            routed_counts_by_layer=[c.tolist() for c in counts],
        )

    @torch.inference_mode()
    def validation_loss(self) -> float:
        """Monitor only the designated dev windows, excluding auxiliary losses."""
        t = self.specs.training
        windows, remainder = divmod(t.monitor_tokens, self.specs.model.context_length)
        end = self.monitor_start + windows
        data = self.validation_dataset
        if data is None or remainder or not windows or self.monitor_start < 0 or end > len(data):
            raise ValueError("Invalid validation_dev monitoring subset")
        total = 0.0
        self.model.eval()
        try:
            for start in range(self.monitor_start, end, t.micro_batch_size):
                x, y = default_collate(
                    [data[i] for i in range(start, min(start + t.micro_batch_size, end))]
                )
                amp_context = (
                    torch.autocast("cuda", dtype=torch.float16)
                    if self.amp
                    else nullcontext()
                )
                with amp_context:
                    ce = _loss(self.model(x.to(self.device)).logits, y.to(self.device))
                total += ce.item() * y.numel()
        finally:
            self.model.train()
        if not math.isfinite(total):
            raise FloatingPointError("Nonfinite validation loss")
        return total / t.monitor_tokens

    def _save(self, name: str):
        numpy_rng = np.random.get_state()
        extra = dict(
            seed=self.seed,
            skipped=self.skipped,
            best_loss=self.best_loss,
            elapsed=self.elapsed,
            monitor_start=self.monitor_start,
            peak_allocated=self.peak_allocated,
            peak_reserved=self.peak_reserved,
            python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),
            numpy_rng=(numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
            cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )
        save_checkpoint(
            self.output_dir / name,
            model=self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            metadata=CheckpointMetadata(step=self.step, tokens_seen=self.tokens_seen, **self.identity),
            extra_state=extra,
        )

    def _validate_resume(self, meta, state):
        required = {
            "skipped",
            "best_loss",
            "elapsed",
            "peak_allocated",
            "peak_reserved",
            "python_rng",
            "numpy_rng",
            "torch_rng",
            "cuda_rng",
            "seed",
            "monitor_start",
        }
        if (
            not required.issubset(state)
            or state["seed"] != self.seed
            or state["monitor_start"] != self.monitor_start
            or meta.tokens_seen != meta.step * self.specs.tokens_per_step
            or not 0 <= state["skipped"] <= meta.step <= self.specs.training.planned_steps
        ):
            raise ValueError("Checkpoint seed, validation subset or data position mismatch")

    def resume(self, path: Path) -> None:
        meta, state = load_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            expected_identity=self.identity,
            validate_state=self._validate_resume,
        )
        self.step, self.skipped = meta.step, state["skipped"]
        self.best_loss, self.elapsed = state["best_loss"], state["elapsed"]
        self.peak_allocated, self.peak_reserved = state["peak_allocated"], state["peak_reserved"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)

    def _restore_metrics(self):
        # Discard rows from attempts after the last durable checkpoint.
        with self.metrics_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = [r for r in reader if int(r["step"]) <= self.step]
        if any(r["run_id"] != self.run_id for r in rows) or [
            int(r["step"]) for r in rows if r["split"] == "train"
        ] != list(range(1, self.step + 1)):
            raise ValueError("Training log does not match checkpoint")
        tmp = self.metrics_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(self.metrics_path)

    def run(self, *, stop_after: int | None = None) -> TrainingRunResult:
        t = self.specs.training
        end = t.planned_steps if stop_after is None else stop_after
        if not self.step < end <= t.planned_steps or len(self.dataset) < end * self.batch_size:
            raise ValueError("Invalid step limit or insufficient training windows")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.step:
            self._restore_metrics()
        start, previous = perf_counter(), self.elapsed
        with self.metrics_path.open("a" if self.step else "x", encoding="utf-8", newline="") as stream:
            writer = None
            while self.step < end:
                facts = self.train_step(self.next_batch())
                facts["routed_counts_by_layer_json"] = json.dumps(facts.pop("routed_counts_by_layer"))
                self.elapsed = previous + perf_counter() - start
                row = dict(
                    run_id=self.run_id,
                    step=self.step,
                    tokens_seen=self.tokens_seen,
                    split="train",
                    **facts,
                    elapsed_seconds=self.elapsed,
                    tokens_per_second=self.tokens_seen / self.elapsed,
                    peak_allocated_vram_mib=self.peak_allocated,
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    if self.step == 1:
                        writer.writeheader()
                writer.writerow(row)
                final = self.step == t.planned_steps
                if self.validation_dataset is not None and (
                    final or self.step % t.monitor_interval_steps == 0
                ):
                    dev = self.validation_loss()
                    writer.writerow(
                        dict(
                            run_id=self.run_id,
                            step=self.step,
                            tokens_seen=self.tokens_seen,
                            split="validation_dev",
                            language_loss=dev,
                        )
                    )
                    if dev < self.best_loss and t.keep_best:
                        self.best_loss = dev
                        self._save("best_dev.pt")
                stream.flush()
                self.elapsed = previous + perf_counter() - start
                if self.step % t.latest_checkpoint_every_steps == 0 or self.step == end:
                    self._save("latest.pt")
        status = "stopped"
        checkpoint = "latest.pt"
        if final:
            checkpoint = "final.pt"
            self._save(checkpoint)
            status = "failed" if self.skipped else "completed"
        return TrainingRunResult(
            self.run_id,
            status,
            self.step - self.skipped,
            self.tokens_seen,
            self.output_dir / checkpoint,
            self.metrics_path,
        )
