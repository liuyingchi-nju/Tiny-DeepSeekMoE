"""Typed experiment settings loaded from the framework YAML files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tinymoe.contracts import ModelSpec


@dataclass(frozen=True, slots=True)
class TrainingSpec:
    """Training values that do not change the model architecture."""

    seeds: tuple[int, ...]
    micro_batch_size: int
    gradient_accumulation_steps: int
    planned_steps: int
    learning_rate: float
    warmup_steps: int
    minimum_lr_ratio: float
    weight_decay: float
    betas: tuple[float, float]
    gradient_clip_norm: float
    precision: str
    latest_checkpoint_every_steps: int

    # TODO(B-CONFIG): add validated loaders for the remaining checkpoint,
    # evaluation and environment values when the runtime implementation starts.


@dataclass(frozen=True, slots=True)
class ExperimentSpecs:
    """One group configuration ready to be passed to the training runtime."""

    model: ModelSpec
    training: TrainingSpec
    group_name: str
    config_fingerprint: str


def load_experiment_specs(
    common_path: Path,
    group_path: Path,
) -> ExperimentSpecs:
    """Parse and validate the frozen YAML prototype into typed specifications."""
    # TODO(B-CONFIG): load and validate common/group YAML, including the Pilot-
    # selected learning rate, before training is permitted to start.
    raise NotImplementedError("TODO(B-CONFIG): implement load_experiment_specs")
