"""Measure Pilot throughput without writing formal artifacts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from tinymoe.assembly import build_model
from tinymoe.data.streams import PackedTokenDataset
from tinymoe.runtime.benchmark import measure_training_throughput
from tinymoe.runtime.config import load_experiment_specs
from tinymoe.runtime.seeding import set_global_seeds
from tinymoe.runtime.trainer import Trainer


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinymoe benchmark")
    parser.add_argument("--common", type=Path, default=Path("configs/common.yaml"))
    parser.add_argument("--group", type=Path, required=True)
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument("--dev-bin", type=Path)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup-steps", type=int, default=10)
    args = parser.parse_args(argv)
    specs = load_experiment_specs(args.common, args.group, pilot_learning_rate=args.learning_rate)
    set_global_seeds(args.seed)
    context = specs.model.context_length
    train = PackedTokenDataset(args.train_bin, context_length=context)
    dev = PackedTokenDataset(args.dev_bin, context_length=context) if args.dev_bin else None
    trainer = Trainer(
        model=build_model(specs.model).to(torch.device(args.device)),
        dataset=train,
        specs=specs,
        seed=args.seed,
        run_id="pilot",
        output_dir=Path("pilot"),
        validation_dataset=dev,
    )
    result = measure_training_throughput(
        trainer=trainer, steps=args.steps, warmup_steps=args.warmup_steps
    )
    print(
        json.dumps(
            dict(
                **asdict(result),
                run_group=specs.group_name,
                seed=args.seed,
                learning_rate=args.learning_rate,
                device=args.device,
                val_dev_nll=trainer.validation_loss() if dev is not None else None,
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
