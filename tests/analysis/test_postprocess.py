"""Aggregation and report tests; owned by C."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

from tinymoe.analysis.postprocess import (
    aggregate_seed_results,
    plot_masking_probe,
    plot_routing_health,
    plot_training_curves,
    write_result_tables,
)


ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "templates"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _headers(template_name: str) -> list[str]:
    with (TEMPLATES / template_name).open(encoding="utf-8", newline="") as handle:
        return next(csv.reader(handle))


def _main_row() -> dict[str, object]:
    return {
        "run_id": "full_s1337",
        "run_group": "deepseekmoe_full",
        "seed": 1337,
        "status": "completed",
        "val_dev_nll": 1.25,
        "val_dev_ppl": 3.49,
        "val_test_nll": 1.5,
        "val_test_ppl": 4.48,
        "final_train_language_loss": 1.4,
        "final_balance_loss": 0.01,
        "param_total": 51_200_000,
        "param_activated_experts": 1_180_000,
        "theoretical_active_ffn_width": 1024,
        "wall_time_seconds": 3500.0,
        "tokens_per_second": 11_400.0,
        "peak_allocated_vram_mib": 2380.0,
        "overflow_skipped_steps": 0,
        "notes": "contract test only",
    }


def _routing_rows(scale: float = 1.0) -> list[dict[str, object]]:
    rows = []
    for group_index, group in enumerate(
        ("deepseekmoe_full", "deepseekmoe_no_balance")
    ):
        for expert_index in range(4):
            load = (expert_index + group_index + 1) * scale
            rows.append(
                {
                    "run_id": f"{group}_s1337",
                    "run_group": group,
                    "seed": 1337,
                    "split": "validation_dev",
                    "split_tokens": 1024,
                    "checkpoint_kind": "final",
                    "layer": 0,
                    "expert_kind": "routed",
                    "expert_index": expert_index,
                    "activated_count": int(100 * load),
                    "assignment_fraction": load / 10,
                    "mean_gate_probability": 0.25 * scale,
                    "load_to_mean_ratio": load,
                    "is_zero_load": False,
                    "notes": "",
                }
            )
    return rows


def _probe_rows(offset: float = 0.0) -> list[dict[str, object]]:
    rows = []
    for group in ("standard_moe", "deepseekmoe_full"):
        baseline = 2.0
        for r in range(3):
            nll = baseline + offset + (0.1 + offset) * r
            rows.append(
                {
                    "run_id": f"{group}_s1337",
                    "run_group": group,
                    "seed": 1337,
                    "split": "validation_test",
                    "checkpoint_kind": "final",
                    "disabled_top_r": r,
                    "routed_experts_before": 8 if group == "standard_moe" else 15,
                    "top_k_routed": 2 if group == "standard_moe" else 3,
                    "remaining_routed": (8 if group == "standard_moe" else 15) - r,
                    "disabled_fraction": r / (8 if group == "standard_moe" else 15),
                    "nll": nll,
                    "delta_nll_from_r0": nll - (baseline + offset),
                }
            )
    return rows


def test_three_seed_summary_reports_sample_std_and_preserves_per_seed_values():
    rows = [
        {
            "run_group": "deepseekmoe_full",
            "seed": 1337,
            "status": "completed",
            "val_dev_nll": 1.0,
            "val_test_nll": 10.0,
        },
        {
            "run_group": "deepseekmoe_full",
            "seed": 2025,
            "status": "completed",
            "val_dev_nll": 2.0,
            "val_test_nll": 20.0,
        },
        {
            "run_group": "deepseekmoe_full",
            "seed": 2026,
            "status": "completed",
            "val_dev_nll": 3.0,
            "val_test_nll": 30.0,
        },
        {
            "run_group": "standard_moe",
            "seed": 1337,
            "status": "completed",
            "val_dev_nll": 5.0,
            "val_test_nll": 50.0,
        },
        {
            "run_group": "standard_moe",
            "seed": 2025,
            "status": "failed",
            "val_dev_nll": 0.001,
            "val_test_nll": 0.001,
        },
    ]

    summaries = aggregate_seed_results(
        rows,
        metric_columns=("val_dev_nll", "val_test_nll"),
    )

    assert len(summaries) == 4
    indexed = {(row["run_group"], row["metric"]): row for row in summaries}

    full = indexed[("deepseekmoe_full", "val_dev_nll")]
    assert full["valid_count"] == 3
    assert full["expected_count"] == 3
    assert full["mean"] == pytest.approx(2.0)
    assert full["sample_std"] == pytest.approx(1.0)
    assert full["per_seed_values"] == {1337: 1.0, 2025: 2.0, 2026: 3.0}
    assert tuple(full["missing_seeds"]) == ()

    incomplete = indexed[("standard_moe", "val_test_nll")]
    assert incomplete["valid_count"] == 1
    assert incomplete["expected_count"] == 3
    assert incomplete["mean"] == pytest.approx(50.0)
    assert incomplete["sample_std"] is None
    assert incomplete["per_seed_values"] == {
        1337: 50.0,
        2025: None,
        2026: None,
    }
    assert tuple(incomplete["missing_seeds"]) == (2025, 2026)


def test_written_tables_and_figures_trace_to_recorded_rows_only(tmp_path: Path):
    main_row = _main_row()
    routing_row = _routing_rows()[0]
    probe_row = _probe_rows()[0]
    output_dir = tmp_path / "tables"

    write_result_tables(
        per_seed_rows=[main_row],
        routing_rows=[routing_row],
        probe_rows=[probe_row],
        output_dir=output_dir,
    )

    expected_files = {
        "main_results.csv": ("main_results.csv", main_row),
        "routing_metrics.csv": ("routing_metrics.csv", routing_row),
        "redundancy_probe.csv": ("redundancy_probe.csv", probe_row),
    }
    for filename, (template_name, expected_row) in expected_files.items():
        with (output_dir / filename).open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == _headers(template_name)
            written = list(reader)
        assert len(written) == 1
        assert written[0]["run_id"] == expected_row["run_id"]
        assert written[0]["seed"] == str(expected_row["seed"])

    assert float(written[0]["nll"]) == pytest.approx(probe_row["nll"])
    assert math.isfinite(float(written[0]["delta_nll_from_r0"]))

    with pytest.raises((KeyError, ValueError)):
        bad_main = dict(main_row)
        del bad_main["seed"]
        write_result_tables(
            per_seed_rows=[bad_main],
            routing_rows=[routing_row],
            probe_rows=[probe_row],
            output_dir=tmp_path / "invalid_schema",
        )

    with pytest.raises(ValueError):
        write_result_tables(
            per_seed_rows=[],
            routing_rows=[],
            probe_rows=[],
            output_dir=tmp_path / "empty_tables",
        )

    training = [
        {
            "run_id": "dense_s1337",
            "run_group": "dense",
            "seed": 1337,
            "step": 100,
            "tokens_seen": 819_200,
            "split": "validation_dev",
            "language_loss": 3.0,
        },
        {
            "run_id": "dense_s1337",
            "run_group": "dense",
            "seed": 1337,
            "step": 200,
            "tokens_seen": 1_638_400,
            "split": "validation_dev",
            "language_loss": 2.5,
        },
        {
            "run_id": "full_s1337",
            "run_group": "deepseekmoe_full",
            "seed": 1337,
            "step": 100,
            "tokens_seen": 819_200,
            "split": "validation_dev",
            "language_loss": 3.2,
        },
        {
            "run_id": "full_s1337",
            "run_group": "deepseekmoe_full",
            "seed": 1337,
            "step": 200,
            "tokens_seen": 1_638_400,
            "split": "validation_dev",
            "language_loss": 2.7,
        },
    ]
    chart_cases = [
        (plot_training_curves, "training_metric_rows", training),
        (plot_routing_health, "routing_rows", _routing_rows()),
        (plot_masking_probe, "probe_rows", _probe_rows()),
    ]
    for function, keyword, rows in chart_cases:
        first_path = tmp_path / f"{function.__name__}_first.png"
        second_path = tmp_path / f"{function.__name__}_second.png"
        function(**{keyword: rows}, output_path=first_path)
        assert first_path.read_bytes().startswith(PNG_SIGNATURE)

        changed_rows = [dict(row) for row in rows]
        if keyword == "training_metric_rows":
            for row in changed_rows:
                row["language_loss"] += 0.4
        elif keyword == "routing_rows":
            for row in changed_rows:
                row["load_to_mean_ratio"] *= 1.5
        else:
            for row in changed_rows:
                row["delta_nll_from_r0"] += 0.25
                row["nll"] += 0.25
        function(**{keyword: changed_rows}, output_path=second_path)
        assert second_path.read_bytes() != first_path.read_bytes()

        empty_path = tmp_path / f"{function.__name__}_empty.png"
        with pytest.raises(ValueError):
            function(**{keyword: []}, output_path=empty_path)
        assert not empty_path.exists()
