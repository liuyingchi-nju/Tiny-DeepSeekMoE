"""Evaluate one completed checkpoint on frozen validation splits."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from tinymoe.analysis.lm_metrics import evaluate_language_model
from tinymoe.analysis.routing_metrics import collect_routing_statistics
from tinymoe.cli.evaluation_support import (
    last_training_facts,
    load_run_for_inference,
    save_manifest,
    verified_token_loader,
    write_template_csv,
)


def _parse_args(argv: Sequence[str] | None):
    parser = argparse.ArgumentParser(prog="tinymoe evaluate")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", default="final.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--dev-bin", type=Path)
    parser.add_argument("--test-bin", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args(argv)


def _main_result_row(loaded, dev_metrics, test_metrics):
    manifest = loaded.manifest
    run = manifest["run"]
    training = manifest["training"]
    last = last_training_facts(loaded)
    ffn = loaded.specs.model.feed_forward
    if ffn.kind == "dense":
        active_width = ffn.expert_width
    else:
        active_width = (ffn.shared_experts + ffn.routed_top_k) * ffn.expert_width
    active_expert_parameters = (
        3
        * loaded.specs.model.d_model
        * active_width
        * loaded.specs.model.num_layers
    )
    return {
        "run_id": run["run_id"],
        "run_group": run["run_group"],
        "seed": run["seed"],
        "status": "completed",
        "val_dev_nll": dev_metrics.nll,
        "val_dev_ppl": dev_metrics.perplexity,
        "val_test_nll": test_metrics.nll,
        "val_test_ppl": test_metrics.perplexity,
        "final_train_language_loss": float(last["language_loss"]),
        "final_balance_loss": float(last["balance_loss_mean"]),
        "param_total": sum(parameter.numel() for parameter in loaded.model.parameters()),
        "param_activated_experts": active_expert_parameters,
        "theoretical_active_ffn_width": active_width,
        "wall_time_seconds": training.get("wall_time_seconds"),
        "tokens_per_second": training.get("tokens_per_second"),
        "peak_allocated_vram_mib": training.get("peak_allocated_vram_mib"),
        "overflow_skipped_steps": training.get("overflow_skipped_steps"),
        "notes": (
            f"checkpoint={loaded.checkpoint_name}; "
            f"dev_tokens={dev_metrics.tokens}; test_tokens={test_metrics.tokens}"
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    loaded = load_run_for_inference(
        args.manifest,
        repo_root=args.repo_root,
        checkpoint_name=args.checkpoint,
        device_name=args.device,
    )
    manifest = loaded.manifest
    run = manifest["run"]
    dev_tokens, test_tokens = loaded.specs.stream_lengths[1:]
    dev_path = args.dev_bin or args.data_dir / "validation_dev.bin"
    test_path = args.test_bin or args.data_dir / "validation_test.bin"
    context = loaded.specs.model.context_length
    dev_loader = verified_token_loader(
        dev_path,
        expected_tokens=dev_tokens,
        expected_sha256=manifest["data"]["validation_dev_sha256"],
        context_length=context,
        batch_size=args.batch_size,
    )
    test_loader = verified_token_loader(
        test_path,
        expected_tokens=test_tokens,
        expected_sha256=manifest["data"]["validation_test_sha256"],
        context_length=context,
        batch_size=args.batch_size,
    )

    dev_metrics = evaluate_language_model(
        loaded.model,
        dev_loader,
        split="validation_dev",
        device=loaded.device,
    )
    test_metrics = evaluate_language_model(
        loaded.model,
        test_loader,
        split="validation_test",
        device=loaded.device,
    )
    main_name = "main_results.csv"
    write_template_csv(
        repo_root=loaded.repo_root,
        template_name="main_results.csv",
        output_path=loaded.manifest_path.parent / main_name,
        rows=[_main_result_row(loaded, dev_metrics, test_metrics)],
    )
    manifest["artifacts"]["main_result_row"] = main_name

    ffn = loaded.specs.model.feed_forward
    routing_name = None
    if ffn.routed_experts > 0:
        routing_rows = []
        for split, loader in (
            ("validation_dev", dev_loader),
            ("validation_test", test_loader),
        ):
            report = collect_routing_statistics(
                loaded.model,
                loader,
                split=split,
                device=loaded.device,
            )
            for stat in report.expert_stats:
                routing_rows.append(
                    {
                        "run_id": run["run_id"],
                        "run_group": run["run_group"],
                        "seed": run["seed"],
                        "split": split,
                        "split_tokens": report.split_tokens,
                        "checkpoint_kind": "final",
                        "layer": stat.layer,
                        "expert_kind": stat.expert_kind,
                        "expert_index": stat.expert_index,
                        "activated_count": stat.activated_count,
                        "assignment_fraction": stat.assignment_fraction,
                        "mean_gate_probability": stat.mean_gate_probability,
                        "load_to_mean_ratio": stat.load_to_mean_ratio,
                        "is_zero_load": stat.is_zero_load,
                        "notes": "full frozen evaluation",
                    }
                )
        routing_name = "routing_metrics.csv"
        write_template_csv(
            repo_root=loaded.repo_root,
            template_name="routing_metrics.csv",
            output_path=loaded.manifest_path.parent / routing_name,
            rows=routing_rows,
        )
        manifest["artifacts"]["routing_metrics_csv"] = routing_name

    manifest["run"]["status"] = "completed"
    manifest["outcome"].update(
        completed_as_planned=True,
        failure_stage=None,
        failure_reason=None,
    )
    save_manifest(loaded)
    print(
        json.dumps(
            {
                "run_id": run["run_id"],
                "validation_dev_nll": dev_metrics.nll,
                "validation_test_nll": test_metrics.nll,
                "routing_metrics_csv": routing_name,
                "status": "completed",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
