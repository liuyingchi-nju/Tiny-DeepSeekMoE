"""Pre-registered run identities, provenance and completion checks."""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from tinymoe.runtime.checkpoint import read_checkpoint
from tinymoe.runtime.config import GROUPS, load_experiment_specs


@dataclass(frozen=True, slots=True)
class RegisteredRun:
    run_id: str
    run_group: str
    config_path: str
    seed: int
    planned_tokens: int
    purpose: str


def load_experiment_matrix(path: Path) -> tuple[RegisteredRun, ...]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        runs = tuple(
            RegisteredRun(
                row["run_id"],
                row["run_group"],
                row["config_path"],
                int(row["seed"]),
                int(row["planned_tokens"]),
                row["purpose"],
            )
            for row in csv.DictReader(stream)
        )
    if len(runs) != 15 or len({r.run_id for r in runs}) != 15:
        raise ValueError("Expected 15 unique run IDs")
    expected = set()
    for group in GROUPS:
        config = f"configs/groups/{group}.yaml"
        # Matrix validation precedes Pilot selection. No training is started.
        specs = load_experiment_specs(
            path.parent / "common.yaml", path.parent.parent / config, pilot_learning_rate=0.0003
        )
        if specs.group_name != group:
            raise ValueError(f"Incorrect group in {config}")
        budget = specs.tokens_per_step * specs.training.planned_steps
        expected.update((group, config, seed, budget) for seed in specs.training.seeds)
    if {(r.run_group, r.config_path, r.seed, r.planned_tokens) for r in runs} != expected or any(
        not re.fullmatch(r"[\w-]+", r.run_id) for r in runs
    ):
        raise ValueError("Invalid run ID, group, config, seed or token budget")
    return runs


def build_run_manifest(
    *,
    registered: RegisteredRun,
    config_fingerprint: str,
    code_commit: str,
    code_dirty: bool,
    data_fingerprints: dict[str, str],
    environment: dict[str, Any],
) -> dict[str, Any]:
    r = registered
    names = {"os_name": "os", "python_version": "python", "torch_version": "torch"}
    env = dict.fromkeys(
        (
            "os",
            "python",
            "torch",
            "cuda_runtime",
            "gpu_name",
            "gpu_vram_mib",
            "nvidia_driver",
            "dependency_lock_sha256",
        )
    )
    env.update({names.get(k, k): v for k, v in environment.items() if k != "dependencies"})
    data = dict.fromkeys(
        (
            "dataset_version",
            "tokenizer_version",
            "train_bin_sha256",
            "validation_dev_sha256",
            "validation_test_sha256",
        )
    )
    data.update(data_fingerprints)
    return {
        "schema_version": "0.1",
        "template_status": "populated",
        "run": dict(
            run_id=r.run_id, status="planned", run_group=r.run_group, purpose=r.purpose, seed=r.seed
        ),
        "configuration": dict(
            config_path=r.config_path, config_sha256=config_fingerprint, decision_log_entry=None
        ),
        "code": dict(git_commit=code_commit, dirty_worktree=code_dirty, entrypoint="tinymoe train"),
        "environment": {"started_at_utc": None, "hostname": None, **env},
        "data": {**data, "planned_tokens": r.planned_tokens, "consumed_tokens": None},
        "training": dict.fromkeys(
            (
                "started_at_utc finished_at_utc planned_steps completed_steps "
                "learning_rate_peak precision gradient_accumulation_steps micro_batch_size "
                "overflow_skipped_steps wall_time_seconds tokens_per_second "
                "peak_allocated_vram_mib peak_reserved_vram_mib"
            ).split()
        ),
        "artifacts": dict.fromkeys(
            (
                "training_metrics_csv routing_metrics_csv main_result_row "
                "redundancy_probe_csv final_checkpoint best_dev_checkpoint log_path stdout_sha256"
            ).split()
        ),
        "outcome": dict.fromkeys(
            ("completed_as_planned", "failure_stage", "failure_reason", "rerun_of")
        ),
        "notes": "",
    }


def write_run_manifest(manifest: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(manifest, tmp, indent=2, sort_keys=True, allow_nan=False)
            tmp.write("\n")
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _check_csv(key, file, run, training, data):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["run_id"] == run["run_id"]]
    if key == "training_metrics_csv":
        steps = [int(r["step"]) for r in rows if r["split"] == "train"]
        return (
            len(steps) == training["planned_steps"]
            and all(n == i for i, n in enumerate(steps, 1))
            and all(
                math.isfinite(float(r["language_loss"]))
                and int(r["tokens_seen"]) * training["planned_steps"]
                == int(r["step"]) * data["planned_tokens"]
                for r in rows
            )
            and all(int(r["overflow_skipped"]) == 0 for r in rows if r["split"] == "train")
            and int(rows[-1]["tokens_seen"]) == data["planned_tokens"]
            and any(r["split"] == "validation_dev" for r in rows)
        )
    if key == "main_result_row":
        return (
            len(rows) == 1
            and rows[0]["run_group"] == run["run_group"]
            and int(rows[0]["seed"]) == run["seed"]
            and all(
                math.isfinite(float(rows[0][k]))
                for k in ("val_dev_nll", "val_test_nll", "val_dev_ppl", "val_test_ppl")
            )
        )
    ff = GROUPS[run["run_group"]]
    expected = {
        (split, layer, kind, i)
        for split in ("validation_dev", "validation_test")
        for layer in range(6)
        for kind, count in (("shared", ff.shared_experts), ("routed", ff.routed_experts))
        for i in range(count)
    }
    observed = [
        (r["split"], int(r["layer"]), r["expert_kind"], int(r["expert_index"]))
        for r in rows
        if r["checkpoint_kind"] == "final"
        and int(r["seed"]) == run["seed"]
        and r["run_group"] == run["run_group"]
    ]
    return len(observed) == len(expected) and set(observed) == expected


def verify_run_manifest(
    path: Path, *, matrix: Path = Path("configs/experiment_matrix.csv")
) -> tuple[str, ...]:
    """Check the recorded run without modifying its status or artifacts."""
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
        run, cfg, code, env, data, t, artifacts, outcome = (
            m.get(k, {})
            for k in (
                "run",
                "configuration",
                "code",
                "environment",
                "data",
                "training",
                "artifacts",
                "outcome",
            )
        )
        if not all(isinstance(v, dict) for v in (run, cfg, code, env, data, t, artifacts, outcome)):
            return ("Invalid manifest sections",)
    except (OSError, ValueError, AttributeError) as exc:
        return (f"Cannot read manifest: {exc}",)
    issues = []
    if run.get("status") != "completed" or outcome.get("completed_as_planned") is not True:
        issues.append("run.status is not completed as planned")
    try:
        registered = {r.run_id: r for r in load_experiment_matrix(matrix)}[run["run_id"]]
        if (run.get("run_group"), run.get("seed"), data.get("planned_tokens")) != (
            registered.run_group,
            registered.seed,
            registered.planned_tokens,
        ):
            issues.append("Run group, seed or budget differs from registry")
        specs = load_experiment_specs(
            matrix.parent / "common.yaml", matrix.parent.parent / registered.config_path
        )
        if specs.config_fingerprint != cfg.get("config_sha256"):
            issues.append("config_sha256 differs from registered configuration")
        if specs.training.planned_steps != t.get(
            "planned_steps"
        ) or specs.training.learning_rate != t.get("learning_rate_peak"):
            issues.append("Training schedule differs from registered configuration")
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        issues.append(f"Cannot verify registered run identity: {exc}")
    if cfg.get("config_path") != f"configs/groups/{run.get('run_group')}.yaml":
        issues.append("Invalid config_path")
    if not re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}", str(code.get("git_commit"))):
        issues.append("Invalid git_commit")
    for obj, key in (
        (cfg, "config_sha256"),
        (env, "dependency_lock_sha256"),
        (data, "train_bin_sha256"),
        (data, "validation_dev_sha256"),
        (data, "validation_test_sha256"),
    ):
        if not re.fullmatch("[a-f0-9]{64}", str(obj.get(key))):
            issues.append(f"Missing or invalid {key}")
    for obj, keys in (
        (data, ("dataset_version", "tokenizer_version")),
        (env, ("os", "torch", "python", "gpu_name")),
    ):
        issues.extend(f"Missing {k}" for k in keys if not obj.get(k))
    for obj, planned, actual in (
        (data, "planned_tokens", "consumed_tokens"),
        (t, "planned_steps", "completed_steps"),
    ):
        if type(obj.get(planned)) is not int or obj[planned] <= 0 or obj.get(actual) != obj[planned]:
            issues.append(f"Invalid budget: {actual} != {planned}")
    if t.get("overflow_skipped_steps") != 0:
        issues.append("Missing or nonzero overflow_skipped_steps")
    keys = [
        "training_metrics_csv",
        "main_result_row",
        "final_checkpoint",
        "best_dev_checkpoint",
        "latest_checkpoint",
    ]
    if run.get("run_group") != "dense":
        keys.append("routing_metrics_csv")
    for key in keys:
        try:
            file = path.parent / artifacts[key]
            if key.endswith("_checkpoint"):
                meta, payload = read_checkpoint(file)
                seed = payload["extra_state"]["seed"]
                del payload
                if (
                    seed != run["seed"]
                    or meta.run_id != run["run_id"]
                    or meta.config_fingerprint != cfg["config_sha256"]
                    or meta.git_commit != code["git_commit"]
                    or meta.data_fingerprint != data["train_bin_sha256"]
                    or not 0 < meta.step <= t["planned_steps"]
                    or meta.tokens_seen * t["planned_steps"] != meta.step * data["planned_tokens"]
                    or (key != "best_dev_checkpoint" and meta.step != t["planned_steps"])
                ):
                    issues.append(f"Incompatible {key}")
            elif not _check_csv(key, file, run, t, data):
                issues.append(f"Incomplete {key}")
        except (OSError, ValueError, KeyError, TypeError, csv.Error, IndexError) as exc:
            issues.append(f"Missing or invalid {key}: {exc}")
    return tuple(issues)
