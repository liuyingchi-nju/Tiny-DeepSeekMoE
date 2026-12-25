"""Run the frozen-model redundancy probe."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from tinymoe.analysis.redundancy_probe import run_masking_probe
from tinymoe.cli.evaluation_support import (
    load_run_for_inference,
    save_manifest,
    verified_token_loader,
    write_template_csv,
)


def _parse_args(argv: Sequence[str] | None):
    parser = argparse.ArgumentParser(prog="tinymoe probe")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", default="final.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--data-bin", type=Path)
    parser.add_argument(
        "--split",
        choices=("validation_dev", "validation_test"),
        default="validation_test",
    )
    parser.add_argument("--r-values", type=int, nargs="+")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    loaded = load_run_for_inference(
        args.manifest,
        repo_root=args.repo_root,
        checkpoint_name=args.checkpoint,
        device_name=args.device,
    )
    run = loaded.manifest["run"]
    defaults = {
        "standard_moe": [0, 1, 2, 3, 4],
        "deepseekmoe_full": [0, 1, 2, 3, 4, 5, 6, 7],
    }
    group = run["run_group"]
    if group not in defaults:
        raise ValueError(
            "The registered redundancy probe supports standard_moe and "
            f"deepseekmoe_full only, got {group!r}"
        )
    r_values = args.r_values if args.r_values is not None else defaults[group]

    if args.split == "validation_dev":
        expected_tokens = loaded.specs.stream_lengths[1]
        expected_hash = loaded.manifest["data"]["validation_dev_sha256"]
        default_bin = args.data_dir / "validation_dev.bin"
    else:
        expected_tokens = loaded.specs.stream_lengths[2]
        expected_hash = loaded.manifest["data"]["validation_test_sha256"]
        default_bin = args.data_dir / "validation_test.bin"
    loader = verified_token_loader(
        args.data_bin or default_bin,
        expected_tokens=expected_tokens,
        expected_sha256=expected_hash,
        context_length=loaded.specs.model.context_length,
        batch_size=args.batch_size,
    )
    records = run_masking_probe(
        loaded.model,
        loader,
        disabled_top_r_values=r_values,
        split=args.split,
        device=loaded.device,
    )
    rows = [
        {
            "run_id": run["run_id"],
            "run_group": group,
            "seed": run["seed"],
            "split": args.split,
            "checkpoint_kind": "final",
            "disabled_top_r": record.disabled_top_r,
            "routed_experts_before": record.routed_experts_before,
            "top_k_routed": record.top_k_routed,
            "remaining_routed": record.remaining_routed,
            "disabled_fraction": record.disabled_fraction,
            "nll": record.nll,
            "delta_nll_from_r0": record.delta_nll_from_r0,
        }
        for record in records
    ]
    output_name = "redundancy_probe.csv"
    write_template_csv(
        repo_root=loaded.repo_root,
        template_name="redundancy_probe.csv",
        output_path=loaded.manifest_path.parent / output_name,
        rows=rows,
    )
    loaded.manifest["artifacts"]["redundancy_probe_csv"] = output_name
    save_manifest(loaded)
    print(
        json.dumps(
            {
                "run_id": run["run_id"],
                "split": args.split,
                "points": [
                    {
                        "disabled_top_r": record.disabled_top_r,
                        "nll": record.nll,
                        "delta_nll_from_r0": record.delta_nll_from_r0,
                    }
                    for record in records
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
