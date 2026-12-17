"""Training-loop interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch import nn
from torch.utils.data import Dataset

from tinymoe.runtime.config import ExperimentSpecs


@dataclass(frozen=True, slots=True)
class TrainingRunResult:
    """Summary returned only after a run reaches a declared terminal state."""

    run_id: str
    status: str
    completed_steps: int
    consumed_tokens: int
    final_checkpoint: Path
    metrics_path: Path


class Trainer:
    """Own optimizer, mixed precision, accumulation, metrics and checkpoints."""

    def __init__(
        self,
        *,
        model: nn.Module,
        dataset: Dataset[Any],
        specs: ExperimentSpecs,
        run_id: str,
        seed: int,
        output_dir: Path,
    ) -> None:
        # TODO(B-TRAINER): retain dependencies and initialize state after inputs
        # have been validated. No training work happens at construction time.
        raise NotImplementedError("TODO(B-TRAINER): implement Trainer")

    def train_step(self, batch: tuple[Any, Any]) -> dict[str, float]:
        """Perform one accumulated optimizer step and return unscaled facts."""
        # TODO(B-TRAINER): implement FP16 autocast, GradScaler, accumulation,
        # clipping, optimizer update and overflow accounting.
        raise NotImplementedError("TODO(B-TRAINER): implement Trainer.train_step")

    def run(self) -> TrainingRunResult:
        """Run, resume or stop according to the frozen training protocol."""
        # TODO(B-TRAINER): coordinate the training loop, periodic validation,
        # checkpoints, logging and resumable terminal states.
        raise NotImplementedError("TODO(B-TRAINER): implement Trainer.run")
