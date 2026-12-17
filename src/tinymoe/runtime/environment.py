"""Execution-environment capture and verification interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class EnvironmentSnapshot:
    """Values that must be traceable in every run manifest."""

    os_name: str
    python_version: str
    torch_version: str
    cuda_runtime: str | None
    gpu_name: str | None
    gpu_vram_mib: int | None
    nvidia_driver: str | None
    dependency_lock_sha256: str | None


def capture_environment() -> EnvironmentSnapshot:
    """Read runtime versions without training or allocating a model."""
    # TODO(B-ENV): query software and device facts and return a typed snapshot.
    raise NotImplementedError("TODO(B-ENV): implement capture_environment")


def write_environment_snapshot(snapshot: EnvironmentSnapshot, path: Path) -> None:
    """Persist an environment snapshot for the run manifest."""
    # TODO(B-ENV): serialize the snapshot deterministically.
    raise NotImplementedError("TODO(B-ENV): implement write_environment_snapshot")


def validate_environment(
    snapshot: EnvironmentSnapshot,
    *,
    expected: dict[str, Any],
) -> None:
    """Reject an environment that does not match the frozen formal-run profile."""
    # TODO(B-ENV): compare required fields and raise an actionable mismatch.
    raise NotImplementedError("TODO(B-ENV): implement validate_environment")
