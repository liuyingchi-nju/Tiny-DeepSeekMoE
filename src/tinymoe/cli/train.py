"""Resolve one registered run, verify its inputs and record its lifecycle."""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from tinymoe.assembly import build_model
from tinymoe.data.streams import PackedTokenDataset
from tinymoe.runtime.config import load_experiment_specs
from tinymoe.runtime.environment import (
    capture_environment,
    validate_environment,
    write_environment_snapshot,
)
from tinymoe.runtime.manifest import build_run_manifest, load_experiment_matrix, write_run_manifest
from tinymoe.runtime.seeding import set_global_seeds
from tinymoe.runtime.trainer import Trainer


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _stream_hash(path: Path, tokens: int) -> str:
    if path.stat().st_size != 2 * tokens:
        raise ValueError(f"Unexpected uint16 token count in {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_args(argv):
    parser = argparse.ArgumentParser(prog="tinymoe train")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--matrix", type=Path, default=Path("configs/experiment_matrix.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--resume", action="store_true", help="Resume latest.pt in this run directory")
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument("--dev-bin", type=Path, required=True)
    parser.add_argument(
        "--test-bin", type=Path, required=True, help="Hashed only, never evaluated here"
    )
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--tokenizer-version", required=True)
    parser.add_argument("--environment", type=Path, required=True, help="Frozen environment JSON")
    parser.add_argument("--decision", required=True, help="Pilot decision log entry")
    parser.add_argument("--monitor-start", required=True, type=int, help="First validation_dev window")
    return parser.parse_args(argv)


def _prepare(args):
    registry = {r.run_id: r for r in load_experiment_matrix(args.matrix)}
    if args.run_id not in registry:
        raise ValueError(f"Unregistered run_id: {args.run_id}")
    run = registry[args.run_id]
    root = args.matrix.resolve().parent.parent
    specs = load_experiment_specs(root / "configs/common.yaml", root / run.config_path)
    snapshot = capture_environment()
    profile = json.loads(args.environment.read_text(encoding="utf-8"))
    for key in (
        "os_name",
        "python_version",
        "torch_version",
        "gpu_name",
        "gpu_vram_mib",
        "cuda_runtime",
        "nvidia_driver",
        "dependency_lock_sha256",
    ):
        if not profile.get(key):
            raise ValueError(f"Missing frozen environment field: {key}")
    validate_environment(snapshot, expected=profile)
    validate_environment(snapshot, expected={"python_version": specs.expected_python})
    if (
        args.monitor_start < 0
        or args.monitor_start * specs.model.context_length + specs.training.monitor_tokens
        >= specs.stream_lengths[1]
    ):
        raise ValueError("Invalid validation_dev monitoring position")
    paths = (args.train_bin, args.dev_bin, args.test_bin)
    if len({p.resolve() for p in paths}) != 3:
        raise ValueError("Data splits must have distinct paths")
    hashes = dict(
        zip(
            ("train_bin_sha256", "validation_dev_sha256", "validation_test_sha256"),
            [_stream_hash(p, n) for p, n in zip(paths, specs.stream_lengths)],
        )
    )
    hashes.update(dataset_version=args.dataset_version, tokenizer_version=args.tokenizer_version)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
    m = build_run_manifest(
        registered=run,
        config_fingerprint=specs.config_fingerprint,
        code_commit=commit,
        code_dirty=dirty,
        data_fingerprints=hashes,
        environment=asdict(snapshot),
    )
    m["configuration"].update(decision_log_entry=args.decision, monitor_start=args.monitor_start)
    output = args.output_dir / run.run_id
    path = output / "run_manifest.json"
    if args.resume:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["run"]["status"] not in ("running", "stopped", "failed"):
            raise ValueError("Run is not resumable")
        for section, keys in (
            ("configuration", m["configuration"]),
            ("data", hashes),
            ("code", ["git_commit"]),
            ("run", ["run_id", "run_group", "seed"]),
            ("environment", ["dependency_lock_sha256", "gpu_name", "nvidia_driver"]),
        ):
            if any(old[section][k] != m[section][k] for k in keys):
                raise ValueError(f"Resume mismatch in {section}")
        m = old
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_environment_snapshot(snapshot, output / "environment.json")
        m["environment"].update(started_at_utc=_timestamp(), hostname=socket.gethostname())
        t = specs.training
        m["training"].update(
            started_at_utc=_timestamp(),
            planned_steps=t.planned_steps,
            learning_rate_peak=t.learning_rate,
            precision=t.precision,
            gradient_accumulation_steps=t.gradient_accumulation_steps,
            micro_batch_size=t.micro_batch_size,
        )
        write_run_manifest(m, path)
    return run, specs, path, m


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    run, specs, path, m = _prepare(args)
    output = path.parent
    stage = "initialization"
    trainer = None
    try:
        set_global_seeds(run.seed)
        context = specs.model.context_length
        train = PackedTokenDataset(args.train_bin, context_length=context)
        dev = PackedTokenDataset(args.dev_bin, context_length=context)
        trainer = Trainer(
            model=build_model(specs.model).to("cuda"),
            dataset=train,
            specs=specs,
            run_id=run.run_id,
            seed=run.seed,
            output_dir=output,
            validation_dataset=dev,
            git_commit=m["code"]["git_commit"],
            data_fingerprint=m["data"]["train_bin_sha256"],
            monitor_start=args.monitor_start,
        )
        if args.resume:
            trainer.resume(output / "latest.pt")
        stage = "training"
        torch.cuda.reset_peak_memory_stats()
        m["run"]["status"] = "running"
        m["outcome"].update(failure_stage=None, failure_reason=None, completed_as_planned=False)
        write_run_manifest(m, path)
        result = trainer.run()
        m["artifacts"].update(
            training_metrics_csv=result.metrics_path.name,
            final_checkpoint=result.final_checkpoint.name,
            best_dev_checkpoint="best_dev.pt",
            latest_checkpoint="latest.pt",
        )
        if result.status != "completed":
            raise FloatingPointError(f"{trainer.skipped} optimizer updates skipped")
        # Final split metrics and routing reports belong to the evaluation stage.
        m["run"]["status"] = "trained"
    except (Exception, KeyboardInterrupt) as exc:
        if args.resume and stage == "initialization":
            raise
        m["run"]["status"] = "stopped" if isinstance(exc, KeyboardInterrupt) else "failed"
        m["outcome"].update(
            failure_stage=stage,
            failure_reason=str(exc) or type(exc).__name__,
            completed_as_planned=False,
        )
        raise
    finally:
        if not args.resume or stage == "training":
            if trainer is not None:
                m["data"]["consumed_tokens"] = trainer.tokens_seen
                m["training"].update(
                    completed_steps=trainer.step - trainer.skipped,
                    overflow_skipped_steps=trainer.skipped,
                    wall_time_seconds=trainer.elapsed,
                    tokens_per_second=(
                        trainer.tokens_seen / trainer.elapsed if trainer.elapsed else None
                    ),
                    peak_allocated_vram_mib=trainer.peak_allocated,
                    peak_reserved_vram_mib=trainer.peak_reserved,
                )
            m["training"]["finished_at_utc"] = _timestamp()
            write_run_manifest(m, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
