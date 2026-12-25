"""Result aggregation, table writing and figure-generation interfaces."""

from __future__ import annotations

import csv
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure


SEEDS = (1337, 2025, 2026)
TEMPLATE_DIR = Path(__file__).resolve().parents[3] / "templates"


def _as_finite_float(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field} must contain finite numeric data")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must contain finite numeric data") from error
    if not math.isfinite(number):
        raise ValueError(f"{field} must contain finite numeric data")
    return number


def aggregate_seed_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric_columns: Sequence[str],
) -> list[dict[str, Any]]:
    """Summarize per-seed results as count, mean and sample standard deviation."""
    grouped: dict[str, dict[int, Mapping[str, Any]]] = {}
    for row in rows:
        if "run_group" not in row or "seed" not in row:
            raise ValueError("each result row requires run_group and seed")
        group = str(row["run_group"])
        try:
            seed = int(row["seed"])
        except (TypeError, ValueError) as error:
            raise ValueError("seed must be an integer") from error
        if seed not in SEEDS:
            raise ValueError(f"seed {seed} is not registered in the experiment protocol")
        group_rows = grouped.setdefault(group, {})
        if seed in group_rows:
            raise ValueError(f"duplicate result row for {group!r}, seed {seed}")
        group_rows[seed] = row

    summaries: list[dict[str, Any]] = []
    for group, seed_rows in grouped.items():
        for metric in metric_columns:
            per_seed: dict[int, float | None] = {}
            for seed in SEEDS:
                row = seed_rows.get(seed)
                if row is None or str(row.get("status", "")).lower() != "completed":
                    per_seed[seed] = None
                    continue
                value = row.get(metric)
                if value is None or value == "":
                    per_seed[seed] = None
                    continue
                per_seed[seed] = _as_finite_float(value, field=metric)

            valid_values = [
                value for value in per_seed.values() if value is not None
            ]
            count = len(valid_values)
            mean = statistics.fmean(valid_values) if count else None
            sample_std = statistics.stdev(valid_values) if count >= 2 else None
            missing = tuple(seed for seed in SEEDS if per_seed[seed] is None)
            summaries.append(
                {
                    "run_group": group,
                    "metric": metric,
                    "valid_count": count,
                    "expected_count": len(SEEDS),
                    "mean": mean,
                    "sample_std": sample_std,
                    "per_seed_values": per_seed,
                    "missing_seeds": missing,
                }
            )
    return summaries


def _template_headers(template_name: str) -> list[str]:
    path = TEMPLATE_DIR / template_name
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration as error:
            raise RuntimeError(f"empty result template: {path}") from error


def _validated_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    headers: Sequence[str],
    table_name: str,
) -> list[Mapping[str, Any]]:
    if not rows:
        raise ValueError(f"{table_name} rows must not be empty")
    expected = set(headers)
    for index, row in enumerate(rows):
        keys = set(row)
        missing = expected - keys
        extra = keys - expected
        if missing or extra:
            raise ValueError(
                f"{table_name} row {index} does not match template columns; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
    return list(rows)


def _write_csv(
    path: Path,
    *,
    headers: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def write_result_tables(
    *,
    per_seed_rows: Sequence[Mapping[str, Any]],
    routing_rows: Sequence[Mapping[str, Any]],
    probe_rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> None:
    """Write traceable result CSVs using the repository table schemas."""
    tables = (
        ("main_results.csv", "main_results.csv", per_seed_rows),
        ("routing_metrics.csv", "routing_metrics.csv", routing_rows),
        ("redundancy_probe.csv", "redundancy_probe.csv", probe_rows),
    )
    prepared = []
    for output_name, template_name, rows in tables:
        headers = _template_headers(template_name)
        validated = _validated_rows(rows, headers=headers, table_name=output_name)
        prepared.append((output_name, headers, validated))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for output_name, headers, rows in prepared:
        _write_csv(output_dir / output_name, headers=headers, rows=rows)


def _save_figure(figure: Figure, output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    figure.clear()


def plot_training_curves(
    *,
    training_metric_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Plot validation curves from recorded raw metrics only."""
    if not training_metric_rows:
        raise ValueError("training_metric_rows must not be empty")

    curves: dict[str, list[tuple[float, list[float]]]] = {}
    for row in training_metric_rows:
        if str(row.get("split", "")).lower() != "validation_dev":
            continue
        group = str(row.get("run_group") or row.get("run_id") or "run")
        tokens = _as_finite_float(row.get("tokens_seen"), field="tokens_seen")
        loss = _as_finite_float(row.get("language_loss"), field="language_loss")
        curves.setdefault(group, [])
        for existing_tokens, values in curves[group]:
            if existing_tokens == tokens:
                values.append(loss)
                break
        else:
            curves[group].append((tokens, [loss]))
    if not curves:
        raise ValueError("no validation_dev language-loss rows to plot")

    figure = Figure(figsize=(8, 4.5))
    axes = figure.add_subplot(1, 1, 1)
    for group, points in curves.items():
        ordered = sorted(points, key=lambda item: item[0])
        x_values = [point[0] for point in ordered]
        means = [statistics.fmean(point[1]) for point in ordered]
        axes.plot(x_values, means, marker="o", label=group)
        if any(len(point[1]) >= 2 for point in ordered):
            deviations = [
                statistics.stdev(point[1]) if len(point[1]) >= 2 else 0.0
                for point in ordered
            ]
            lower = [mean - dev for mean, dev in zip(means, deviations, strict=True)]
            upper = [mean + dev for mean, dev in zip(means, deviations, strict=True)]
            axes.fill_between(x_values, lower, upper, alpha=0.15)
    axes.set_xlabel("Tokens seen")
    axes.set_ylabel("Validation language-model loss")
    axes.set_title("Validation curves on validation_dev")
    axes.grid(True, alpha=0.25)
    axes.legend()
    _save_figure(figure, output_path)


def plot_routing_health(
    *,
    routing_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Plot the pre-registered routing-health comparison."""
    if not routing_rows:
        raise ValueError("routing_rows must not be empty")
    grouped: dict[str, list[float]] = {}
    for row in routing_rows:
        if str(row.get("expert_kind", "routed")).lower() != "routed":
            continue
        group = str(row.get("run_group") or row.get("run_id") or "run")
        ratio = _as_finite_float(
            row.get("load_to_mean_ratio"), field="load_to_mean_ratio"
        )
        grouped.setdefault(group, []).append(ratio)
    if not grouped:
        raise ValueError("no routed-expert load ratios to plot")

    figure = Figure(figsize=(7, 4.5))
    axes = figure.add_subplot(1, 1, 1)
    labels = list(grouped)
    values = [grouped[label] for label in labels]
    axes.boxplot(values, positions=range(1, len(labels) + 1), widths=0.5)
    axes.set_xticks(range(1, len(labels) + 1), labels)
    axes.set_ylabel("Expert load / mean routed load")
    axes.set_title("Routed-expert load distribution")
    axes.grid(True, axis="y", alpha=0.25)
    _save_figure(figure, output_path)


def plot_masking_probe(
    *,
    probe_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Plot frozen-model NLL sensitivity to disabled high-probability experts."""
    if not probe_rows:
        raise ValueError("probe_rows must not be empty")
    curves: dict[str, dict[float, list[float]]] = {}
    for row in probe_rows:
        group = str(row.get("run_group") or row.get("run_id") or "run")
        fraction = _as_finite_float(
            row.get("disabled_fraction"), field="disabled_fraction"
        )
        delta = _as_finite_float(
            row.get("delta_nll_from_r0"), field="delta_nll_from_r0"
        )
        curves.setdefault(group, {}).setdefault(fraction, []).append(delta)
    if not curves:
        raise ValueError("no masking-probe rows to plot")

    figure = Figure(figsize=(7, 4.5))
    axes = figure.add_subplot(1, 1, 1)
    for group, points in curves.items():
        ordered = sorted(points.items())
        x_values = [point[0] for point in ordered]
        means = [statistics.fmean(point[1]) for point in ordered]
        axes.plot(x_values, means, marker="o", label=group)
        if any(len(point[1]) >= 2 for point in ordered):
            deviations = [
                statistics.stdev(point[1]) if len(point[1]) >= 2 else 0.0
                for point in ordered
            ]
            lower = [mean - dev for mean, dev in zip(means, deviations, strict=True)]
            upper = [mean + dev for mean, dev in zip(means, deviations, strict=True)]
            axes.fill_between(x_values, lower, upper, alpha=0.15)
    axes.set_xlabel("Fraction of routed experts disabled per token")
    axes.set_ylabel("Validation NLL increase from r=0")
    axes.set_title("Frozen-model masking probe")
    axes.grid(True, alpha=0.25)
    axes.legend()
    _save_figure(figure, output_path)
