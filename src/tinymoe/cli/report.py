"""Aggregate raw results into approved tables and figures."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tinymoe.analysis.postprocess import (
    plot_masking_probe,
    plot_routing_health,
    plot_training_curves,
    write_result_tables,
)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write approved result tables and figures from recorded CSV rows."
    )
    parser.add_argument("--per-seed", type=Path, required=True)
    parser.add_argument("--routing", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--training-metrics", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    main_rows = _read_csv(args.per_seed)
    routing_rows = _read_csv(args.routing)
    probe_rows = _read_csv(args.probe)
    write_result_tables(
        per_seed_rows=main_rows,
        routing_rows=routing_rows,
        probe_rows=probe_rows,
        output_dir=args.output_dir,
    )
    plot_routing_health(
        routing_rows=routing_rows,
        output_path=args.output_dir / "routing_health.png",
    )
    plot_masking_probe(
        probe_rows=probe_rows,
        output_path=args.output_dir / "masking_probe.png",
    )
    if args.training_metrics is not None:
        plot_training_curves(
            training_metric_rows=_read_csv(args.training_metrics),
            output_path=args.output_dir / "validation_curves.png",
        )
    print(f"Wrote result tables and figures to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
