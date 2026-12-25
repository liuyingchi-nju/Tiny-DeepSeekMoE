"""Execution environment snapshot and formal run preflight."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class EnvironmentSnapshot:
    os_name: str
    python_version: str
    torch_version: str
    cuda_runtime: str | None
    gpu_name: str | None
    gpu_vram_mib: int | None
    nvidia_driver: str | None
    dependency_lock_sha256: str | None
    dependencies: tuple[str, ...] = ()


def capture_environment() -> EnvironmentSnapshot:
    gpu = torch.cuda.is_available()
    driver = None
    if gpu:
        try:
            driver = (
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    text=True,
                    timeout=5,
                )
                .splitlines()[0]
                .strip()
            )
        except (OSError, subprocess.SubprocessError, IndexError):
            pass
    packages = tuple(sorted(f"{d.name}=={d.version}" for d in distributions()))
    digest = hashlib.sha256("\n".join(packages).encode()).hexdigest()
    return EnvironmentSnapshot(
        platform.platform(),
        platform.python_version(),
        str(torch.__version__),
        torch.version.cuda,
        torch.cuda.get_device_name() if gpu else None,
        (
            torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory // 2**20
            if gpu
            else None
        ),
        driver,
        digest,
        packages,
    )


def write_environment_snapshot(snapshot: EnvironmentSnapshot, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(snapshot), sort_keys=True, indent=2) + "\n", encoding="utf-8")


def validate_environment(snapshot: EnvironmentSnapshot, *, expected: dict[str, Any]) -> None:
    actual = asdict(snapshot)
    errors = []
    for key, wanted in expected.items():
        value = actual.get(key)
        if key == "python_version" and isinstance(wanted, str) and value.startswith(wanted + "."):
            continue
        if key == "dependencies":
            wanted = tuple(wanted)
        if key not in actual or value != wanted:
            errors.append(f"{key}: expected {wanted!r}, got {value!r}")
    if errors:
        raise ValueError("Environment mismatch: " + ", ".join(errors))
