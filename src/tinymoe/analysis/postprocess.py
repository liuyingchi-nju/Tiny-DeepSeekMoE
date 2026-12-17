"""Result aggregation, table writing and figure-generation interfaces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def aggregate_seed_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric_columns: Sequence[str],
) -> list[dict[str, Any]]:
    """Summarize per-seed results as count, mean and sample standard deviation."""
    # TODO(C-REPORT): group completed rows by registered run group and metric,
    # preserving per-seed values and handling failed/missing seeds explicitly.
    raise NotImplementedError("TODO(C-REPORT): implement aggregate_seed_results")


def write_result_tables(
    *,
    per_seed_rows: Sequence[Mapping[str, Any]],
    routing_rows: Sequence[Mapping[str, Any]],
    probe_rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> None:
    """Write traceable result CSVs using the repository table schemas."""
    # TODO(C-REPORT): write main, routing and probe tables without inventing rows.
    raise NotImplementedError("TODO(C-REPORT): implement write_result_tables")


def plot_training_curves(
    *,
    training_metric_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Plot validation curves from recorded raw metrics only."""
    # TODO(C-REPORT): produce the token-budget comparison figure with seed spread.
    raise NotImplementedError("TODO(C-REPORT): implement plot_training_curves")


def plot_routing_health(
    *,
    routing_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Plot the pre-registered routing-health comparison."""
    # TODO(C-REPORT): visualize Full versus No Balance expert load or collapse.
    raise NotImplementedError("TODO(C-REPORT): implement plot_routing_health")


def plot_masking_probe(
    *,
    probe_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Plot frozen-model NLL sensitivity to disabled high-probability experts."""
    # TODO(C-REPORT): visualize masked fraction against delta NLL by run group.
    raise NotImplementedError("TODO(C-REPORT): implement plot_masking_probe")
