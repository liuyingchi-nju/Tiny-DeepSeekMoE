"""Routing-intervention redundancy probe interfaces."""

from __future__ import annotations

import operator
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tinymoe.contracts import LanguageModel, RoutingIntervention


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


def _state_fingerprint(model: LanguageModel) -> dict[str, tuple[int, int, int]]:
    if not isinstance(model, nn.Module):
        return {}
    state: dict[str, tuple[int, int, int]] = {}
    for kind, values in (
        ("parameter", model.named_parameters()),
        ("buffer", model.named_buffers()),
    ):
        for name, value in values:
            state[f"{kind}:{name}"] = (
                id(value),
                int(value.data_ptr()),
                int(value._version),
            )
    return state


def _run_frozen_pass(
    model: LanguageModel,
    batches: Sequence[tuple[Tensor, Tensor]],
    *,
    disabled_top_r: int,
    device: torch.device | str,
) -> tuple[float, int, int, int]:
    intervention = RoutingIntervention(
        disabled_top_r=disabled_top_r,
        renormalize=False,
    )
    loss_sum = 0.0
    token_count = 0
    routed_experts: int | None = None
    top_k: int | None = None

    with torch.no_grad():
        for input_ids, targets in batches:
            input_ids = input_ids.to(device=device, dtype=torch.long)
            targets = targets.to(device=device, dtype=torch.long)
            if input_ids.shape != targets.shape:
                raise ValueError("input_ids and targets must have the same shape")
            if targets.numel() == 0:
                continue

            output = model(input_ids, routing_intervention=intervention)
            active_traces = [
                trace for trace in output.routing_traces if trace is not None
            ]
            if not active_traces:
                raise ValueError("masking probe requires an MoE routing trace")

            for trace in active_traces:
                probabilities = trace.probabilities
                selected = trace.selected_indices
                if probabilities.ndim != 2 or selected.ndim != 2:
                    raise ValueError("routing trace tensors must be rank two")
                if probabilities.shape[0] != input_ids.numel():
                    raise ValueError("routing trace rows must equal token count")
                current_experts = int(probabilities.shape[1])
                current_top_k = int(selected.shape[1])
                if routed_experts is None:
                    routed_experts = current_experts
                    top_k = current_top_k
                elif (
                    current_experts != routed_experts
                    or current_top_k != top_k
                ):
                    raise ValueError("routing topology changed during masking probe")

            logits = output.logits
            if logits.ndim != 3 or logits.shape[:2] != targets.shape:
                raise ValueError(
                    "model logits must have shape [batch, sequence, vocabulary]"
                )
            vocabulary = logits.shape[-1]
            loss_sum += (
                F.cross_entropy(
                    logits.reshape(-1, vocabulary).float(),
                    targets.reshape(-1),
                    reduction="sum",
                )
                .double()
                .item()
            )
            token_count += targets.numel()

    if token_count == 0 or routed_experts is None or top_k is None:
        raise ValueError("masking probe produced no evaluated tokens")
    return loss_sum / token_count, routed_experts, top_k, token_count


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
    requested = [operator.index(value) for value in disabled_top_r_values]
    if not requested:
        raise ValueError("disabled_top_r_values must not be empty")
    if any(value < 0 for value in requested):
        raise ValueError("disabled_top_r values must be non-negative")

    batch_list = list(batches)
    if not batch_list:
        raise ValueError("masking probe requires at least one batch")
    if isinstance(model, nn.Module):
        model.eval()

    initial_state = _state_fingerprint(model)
    evaluation_order = list(dict.fromkeys([0, *requested]))
    results: dict[int, MaskingProbeRecord] = {}
    baseline_nll: float | None = None
    routed_experts: int | None = None
    top_k: int | None = None

    for r in evaluation_order:
        if r != 0 and routed_experts is not None and top_k is not None:
            if routed_experts - r < top_k:
                raise ValueError(
                    f"disabled_top_r={r} leaves fewer than Top-K={top_k} experts"
                )

        nll, layer_experts, layer_top_k, _tokens = _run_frozen_pass(
            model,
            batch_list,
            disabled_top_r=r,
            device=device,
        )
        if _state_fingerprint(model) != initial_state:
            raise RuntimeError(
                "model parameters or buffers changed during the frozen-model probe"
            )

        if routed_experts is None:
            routed_experts = layer_experts
            top_k = layer_top_k
            if routed_experts - r < top_k:
                raise ValueError(
                    f"disabled_top_r={r} leaves fewer than Top-K={top_k} experts"
                )
        if r == 0:
            baseline_nll = nll

        assert baseline_nll is not None
        results[r] = MaskingProbeRecord(
            disabled_top_r=r,
            routed_experts_before=routed_experts,
            top_k_routed=top_k,
            remaining_routed=routed_experts - r,
            disabled_fraction=r / routed_experts,
            nll=nll,
            delta_nll_from_r0=nll - baseline_nll,
        )

    return tuple(results[r] for r in requested)
