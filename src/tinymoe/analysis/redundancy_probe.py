"""Routing-intervention redundancy probe interfaces."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from tinymoe.contracts import LanguageModel


@dataclass(frozen=True, slots=True)
class MaskingProbeRecord:
    """One disabled-Top-r evaluation point for a frozen MoE checkpoint."""

    disabled_top_r: int
    routed_experts_before: int
    top_k_routed: int
    remaining_routed: int
    disabled_fraction: float
    nll: float
    delta_nll_from_r0: float | None


def run_masking_probe(
    model: LanguageModel,
    batches: Iterable[tuple[Tensor, Tensor]],
    *,
    disabled_top_r_values: Sequence[int],
    split: str,
    device: torch.device | str,
) -> tuple[MaskingProbeRecord, ...]:
    """Evaluate frozen-model NLL while disabling each requested Top-r count.

    The caller supplies frozen inference batches. The model is queried through
    ``RoutingIntervention(disabled_top_r=r, renormalize=False)`` so this module
    does not reach into private router attributes.
    """
    # TODO(C-PROBE): evaluate every r with the shared intervention contract and
    # calculate token-weighted NLL deltas against r=0.
    raise NotImplementedError("TODO(C-PROBE): implement run_masking_probe")
