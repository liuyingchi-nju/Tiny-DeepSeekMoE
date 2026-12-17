"""Run-manifest and experiment-registry interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class RegisteredRun:
    """One immutable identity row from the pre-registered experiment matrix."""

    run_id: str
    run_group: str
    config_path: str
    seed: int
    planned_tokens: int
    purpose: str


def load_experiment_matrix(path: Path) -> tuple[RegisteredRun, ...]:
    """Read and validate the 15-run matrix without executing any run."""
    # TODO(B-MANIFEST): parse CSV, check uniqueness and cross-check config files.
    raise NotImplementedError("TODO(B-MANIFEST): implement load_experiment_matrix")


def build_run_manifest(
    *,
    registered: RegisteredRun,
    config_fingerprint: str,
    code_commit: str,
    code_dirty: bool,
    data_fingerprints: dict[str, str],
    environment: dict[str, Any],
) -> dict[str, Any]:
    """Create the initial manifest before an experiment starts."""
    # TODO(B-MANIFEST): populate the approved manifest schema without inventing
    # unmeasured timing or result values.
    raise NotImplementedError("TODO(B-MANIFEST): implement build_run_manifest")


def write_run_manifest(manifest: dict[str, Any], path: Path) -> None:
    """Write a manifest atomically."""
    # TODO(B-MANIFEST): serialize deterministically and replace atomically.
    raise NotImplementedError("TODO(B-MANIFEST): implement write_run_manifest")


def verify_run_manifest(path: Path) -> tuple[str, ...]:
    """Return a tuple of concrete problems; an empty tuple means verified."""
    # TODO(B-MANIFEST): validate identity, hashes, budget, artifacts and terminal state.
    raise NotImplementedError("TODO(B-MANIFEST): implement verify_run_manifest")
