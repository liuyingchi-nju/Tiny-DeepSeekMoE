"""Atomic checkpoints containing tensors and primitive values only."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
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
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        metadata=asdict(metadata),
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scaler=scaler.state_dict() if scaler is not None else None,
        extra_state=extra_state or {},
    )
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            torch.save(payload, tmp)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def read_checkpoint(path: Path, map_location: str = "cpu") -> tuple[CheckpointMetadata, dict]:
    try:
        state = torch.load(path, map_location=map_location, weights_only=True)
        meta = CheckpointMetadata(**state["metadata"])
        if (
            not meta.run_id
            or type(meta.step) is not int
            or type(meta.tokens_seen) is not int
            or meta.step < 0
            or meta.tokens_seen < 0
            or not all(isinstance(state[k], dict) for k in ("model", "optimizer", "extra_state"))
            or not isinstance(state["optimizer"].get("state"), dict)
            or not isinstance(state["optimizer"].get("param_groups"), list)
            or (state["scaler"] is not None and not isinstance(state["scaler"], dict))
        ):
            raise ValueError("Missing checkpoint fields")
    except OSError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid checkpoint {path}: {exc}") from exc
    return meta, state


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Any | None = None,
    scaler: Any | None = None,
    map_location: str = "cpu",
    expected_identity: dict[str, str] | None = None,
    validate_state: Callable[[CheckpointMetadata, dict], None] | None = None,
) -> tuple[CheckpointMetadata, dict[str, Any]]:
    meta, state = read_checkpoint(path, map_location)
    for key, value in (expected_identity or {}).items():
        if asdict(meta).get(key) != value:
            raise ValueError(f"Checkpoint identity mismatch: {key}")
    if validate_state is not None:
        validate_state(meta, state["extra_state"])
    current, saved = model.state_dict(), state["model"]
    if current.keys() != saved.keys() or any(
        not torch.is_tensor(saved[k]) or saved[k].shape != v.shape for k, v in current.items()
    ):
        raise ValueError("Incompatible checkpoint model")
    if optimizer is not None:
        groups = state["optimizer"].get("param_groups", [])
        if [len(g["params"]) for g in groups] != [len(g["params"]) for g in optimizer.param_groups]:
            raise ValueError("Incompatible checkpoint optimizer")
    if scaler is not None:
        if state["scaler"] is None or scaler.state_dict().keys() != state["scaler"].keys():
            raise ValueError("Incompatible checkpoint scaler")
        scaler.load_state_dict(state["scaler"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    model.load_state_dict(saved)
    return meta, state["extra_state"]
