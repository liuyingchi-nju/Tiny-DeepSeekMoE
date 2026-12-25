"""Shared checkpoint loading and artifact-writing helpers for inference commands."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from tinymoe.assembly import build_model
from tinymoe.data.streams import PackedTokenDataset
from tinymoe.runtime.checkpoint import CheckpointMetadata, load_checkpoint
from tinymoe.runtime.config import ExperimentSpecs, load_experiment_specs


@dataclass(slots=True)
class LoadedRun:
    manifest_path: Path
    manifest: dict[str, Any]
    repo_root: Path
    specs: ExperimentSpecs
    model: nn.Module
    device: torch.device
    checkpoint_name: str
    checkpoint_metadata: CheckpointMetadata


def _resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    return device


def load_run_for_inference(
    manifest_path: Path,
    *,
    repo_root: Path,
    checkpoint_name: str,
    device_name: str,
) -> LoadedRun:
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    status = manifest.get("run", {}).get("status")
    if status not in ("trained", "completed"):
        raise ValueError(f"Run must be trained or completed before inference, got {status!r}")

    root = Path(repo_root).resolve()
    configuration = manifest["configuration"]
    specs = load_experiment_specs(
        root / "configs/common.yaml",
        root / configuration["config_path"],
    )
    if specs.config_fingerprint != configuration["config_sha256"]:
        raise ValueError("Current configuration does not match the run manifest")

    run = manifest["run"]
    if (
        specs.group_name != run["run_group"]
        or not isinstance(run["seed"], int)
    ):
        raise ValueError("Manifest run identity does not match configuration")

    device = _resolve_device(device_name)
    checkpoint = Path(checkpoint_name)
    if not checkpoint.is_absolute():
        checkpoint = manifest_path.parent / checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    model = build_model(specs.model)
    identity = dict(
        run_id=run["run_id"],
        config_fingerprint=configuration["config_sha256"],
        git_commit=manifest["code"]["git_commit"],
        data_fingerprint=manifest["data"]["train_bin_sha256"],
    )
    metadata, _state = load_checkpoint(
        checkpoint,
        model=model,
        map_location="cpu",
        expected_identity=identity,
    )
    model.to(device)
    model.eval()
    return LoadedRun(
        manifest_path=manifest_path,
        manifest=manifest,
        repo_root=root,
        specs=specs,
        model=model,
        device=device,
        checkpoint_name=checkpoint.name,
        checkpoint_metadata=metadata,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_token_loader(
    path: Path,
    *,
    expected_tokens: int,
    expected_sha256: str,
    context_length: int,
    batch_size: int,
) -> DataLoader:
    path = Path(path)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != 2 * expected_tokens:
        raise ValueError(
            f"Unexpected uint16 token count in {path}: "
            f"{path.stat().st_size} bytes, expected {2 * expected_tokens}"
        )
    actual_sha256 = _sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}")
    dataset = PackedTokenDataset(path, context_length=context_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def last_training_facts(loaded: LoadedRun) -> dict[str, Any]:
    relative = loaded.manifest["artifacts"]["training_metrics_csv"]
    if not relative:
        raise ValueError("Manifest has no training metrics artifact")
    path = loaded.manifest_path.parent / relative
    run_id = loaded.manifest["run"]["run_id"]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["run_id"] == run_id and row["split"] == "train"
        ]
    if not rows:
        raise ValueError("Training metrics contain no train rows for the run")
    return rows[-1]


def write_template_csv(
    *,
    repo_root: Path,
    template_name: str,
    output_path: Path,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        raise ValueError("refusing to write an empty result table")
    with (repo_root / "templates" / template_name).open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        headers = next(csv.reader(handle))
    expected = set(headers)
    for index, row in enumerate(rows):
        if set(row) != expected:
            raise ValueError(
                f"row {index} does not match {template_name}; "
                f"missing={sorted(expected - set(row))}, "
                f"extra={sorted(set(row) - expected)}"
            )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)


def save_manifest(loaded: LoadedRun) -> None:
    from tinymoe.runtime.manifest import write_run_manifest

    write_run_manifest(loaded.manifest, loaded.manifest_path)
