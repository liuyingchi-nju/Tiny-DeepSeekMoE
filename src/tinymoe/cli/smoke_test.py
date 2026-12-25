"""Run the short Dense and Full integration smoke checks."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from tinymoe.assembly import build_model
from tinymoe.runtime.config import load_experiment_specs
from tinymoe.runtime.seeding import set_global_seeds


def _run_component_check(
    root: Path,
    *,
    group: str,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    set_global_seeds(seed)
    specs = load_experiment_specs(
        root / "configs/common.yaml",
        root / "configs/groups" / f"{group}.yaml",
        pilot_learning_rate=0.0003,
    )
    model = build_model(specs.model).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(
        0,
        specs.model.vocab_size,
        (2, 32),
        generator=generator,
    ).to(device)
    targets = torch.randint(
        0,
        specs.model.vocab_size,
        (2, 32),
        generator=generator,
    ).to(device)
    initial_embedding = model.embedding.weight.detach().float().clone()

    optimizer.zero_grad(set_to_none=True)
    amp_context = (
        torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
    )
    with amp_context:
        output = model(input_ids)
        ce = F.cross_entropy(
            output.logits.flatten(0, 1).float(),
            targets.flatten(),
        )
        auxiliary = (
            torch.stack(output.auxiliary_losses).float()
            if output.auxiliary_losses
            else None
        )
        loss = ce if auxiliary is None else ce + auxiliary.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError(f"{group} produced a nonfinite loss")
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    if torch.equal(model.embedding.weight.detach().float(), initial_embedding):
        raise RuntimeError(f"{group} parameters did not update")

    dense = specs.model.feed_forward.kind == "dense"
    if dense:
        if output.auxiliary_losses or any(trace is not None for trace in output.routing_traces):
            raise RuntimeError("Dense smoke check unexpectedly emitted MoE facts")
    else:
        expected_layers = specs.model.num_layers
        if len(output.auxiliary_losses) != expected_layers or not all(
            trace is not None for trace in output.routing_traces
        ):
            raise RuntimeError("MoE smoke check returned incomplete layer facts")
        router_grad = max(
            (
                parameter.grad.norm().item()
                for block in model.blocks
                for parameter in block.ffn.router.parameters()
                if parameter.grad is not None
            ),
            default=0.0,
        )
        if not router_grad > 0:
            raise RuntimeError("MoE router did not receive a gradient")

    value = float(loss.detach().float())
    if not math.isfinite(value):
        raise FloatingPointError(f"{group} loss became nonfinite")
    return {
        "group": group,
        "device": str(device),
        "loss": value,
        "logits_shape": list(output.logits.shape),
        "auxiliary_layers": len(output.auxiliary_losses),
        "routing_layers": sum(trace is not None for trace in output.routing_traces),
        "status": "passed",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinymoe smoke-test")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    results = [
        _run_component_check(
            args.repo_root.resolve(),
            group=group,
            device=device,
            seed=args.seed,
        )
        for group in ("dense", "deepseekmoe_full")
    ]
    print(json.dumps({"status": "passed", "checks": results}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
