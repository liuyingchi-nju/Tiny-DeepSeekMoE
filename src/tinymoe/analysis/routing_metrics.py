"""Expert-load and routing-health aggregation interfaces."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from tinymoe.contracts import LanguageModel


ExpertKind = Literal["shared", "routed"]


@dataclass(frozen=True, slots=True)
class ExpertRoutingStat:
    """One row in the long-format expert routing statistics table."""

    layer: int
    expert_kind: ExpertKind
    expert_index: int
    activated_count: int
    assignment_fraction: float
    mean_gate_probability: float | None
    load_to_mean_ratio: float | None
    is_zero_load: bool


@dataclass(frozen=True, slots=True)
class RoutingReport:
    """Detached routing statistics collected over one evaluation split."""

    split: str
    split_tokens: int
    expert_stats: tuple[ExpertRoutingStat, ...]


def collect_routing_statistics(
    model: LanguageModel,
    batches: Iterable[tuple[Tensor, Tensor]],
    *,
    split: str,
    device: torch.device | str,
) -> RoutingReport:
    """Collect per-layer, per-expert routing facts from ordinary forward passes."""
    # TODO(C-ROUTING-STATS): accumulate token assignments, probability mass and
    # shared-expert activation counts, then derive health metrics and dead experts.
    raise NotImplementedError(
        "TODO(C-ROUTING-STATS): implement collect_routing_statistics"
    )
