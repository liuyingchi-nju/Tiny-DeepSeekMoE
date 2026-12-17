"""Checkpoint persistence interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch import nn


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    """Small state needed to resume and trace a checkpoint."""

    run_id: str
    step: int
    tokens_seen: int
    config_fingerprint: str
    git_commit: str
    data_fingerprint: str


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Any,
    scaler: Any,
    metadata: CheckpointMetadata,
    extra_state: dict[str, Any] | None = None,
) -> None:
    """Persist an atomic, resumable checkpoint."""
    # TODO(B-CHECKPOINT): save model, optimizer, scaler, data position and metadata.
    raise NotImplementedError("TODO(B-CHECKPOINT): implement save_checkpoint")


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Any | None = None,
    scaler: Any | None = None,
    map_location: str = "cpu",
) -> tuple[CheckpointMetadata, dict[str, Any]]:
    """Restore a checkpoint and return metadata plus non-model runtime state."""
    # TODO(B-CHECKPOINT): validate compatibility and restore resumable state.
    raise NotImplementedError("TODO(B-CHECKPOINT): implement load_checkpoint")
