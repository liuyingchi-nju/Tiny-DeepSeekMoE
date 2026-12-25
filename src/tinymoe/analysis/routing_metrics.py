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


@dataclass(slots=True)
class _LayerAccumulator:
    expert_count: int
    top_k: int
    activated_counts: list[int]
    probability_sums: list[float]


def _shared_expert_count(model: LanguageModel) -> int:
    spec = getattr(model, "spec", None)
    feed_forward = getattr(spec, "feed_forward", None)
    count = getattr(feed_forward, "shared_experts", None)
    if count is None:
        raise AttributeError(
            "collect_routing_statistics requires the public "
            "model.spec.feed_forward.shared_experts metadata"
        )
    count = int(count)
    if count < 0:
        raise ValueError("shared expert count must be non-negative")
    return count


def collect_routing_statistics(
    model: LanguageModel,
    batches: Iterable[tuple[Tensor, Tensor]],
    *,
    split: str,
    device: torch.device | str,
) -> RoutingReport:
    """Collect per-layer, per-expert routing facts from ordinary forward passes."""
    shared_count = _shared_expert_count(model)
    if isinstance(model, torch.nn.Module):
        model.eval()

    accumulators: dict[int, _LayerAccumulator] = {}
    total_tokens = 0

    with torch.inference_mode():
        for input_ids, _targets in batches:
            input_ids = input_ids.to(device=device, dtype=torch.long)
            output = model(input_ids)
            if input_ids.ndim < 1:
                raise ValueError("input_ids must have at least one dimension")
            batch_tokens = int(input_ids.numel())
            traces = output.routing_traces

            for layer, trace in enumerate(traces):
                if trace is None:
                    continue
                probabilities = trace.probabilities.detach().to(
                    device="cpu", dtype=torch.float64
                )
                selected = trace.selected_indices.detach().to(
                    device="cpu", dtype=torch.long
                )
                if probabilities.ndim != 2 or selected.ndim != 2:
                    raise ValueError("routing trace tensors must be rank two")
                if probabilities.shape[0] != batch_tokens or selected.shape[0] != batch_tokens:
                    raise ValueError(
                        "routing traces must contain exactly one row per token"
                    )

                expert_count = int(probabilities.shape[1])
                top_k = int(selected.shape[1])
                if expert_count <= 0 or not (1 <= top_k <= expert_count):
                    raise ValueError("routing trace has invalid expert or Top-K shape")
                if int(selected.min()) < 0 or int(selected.max()) >= expert_count:
                    raise ValueError("routing trace contains an expert index out of range")

                accumulator = accumulators.get(layer)
                if accumulator is None:
                    accumulator = _LayerAccumulator(
                        expert_count=expert_count,
                        top_k=top_k,
                        activated_counts=[0] * expert_count,
                        probability_sums=[0.0] * expert_count,
                    )
                    accumulators[layer] = accumulator
                elif (
                    accumulator.expert_count != expert_count
                    or accumulator.top_k != top_k
                ):
                    raise ValueError("routing trace shape changed within one evaluation")

                counts = torch.bincount(
                    selected.reshape(-1), minlength=expert_count
                )
                for expert_index in range(expert_count):
                    accumulator.activated_counts[expert_index] += int(
                        counts[expert_index].item()
                    )
                    accumulator.probability_sums[expert_index] += float(
                        probabilities[:, expert_index].sum().item()
                    )

            total_tokens += batch_tokens

    if total_tokens == 0:
        raise ValueError("routing evaluation produced no tokens")

    expert_stats: list[ExpertRoutingStat] = []
    for layer in sorted(accumulators):
        accumulator = accumulators[layer]
        for shared_index in range(shared_count):
            expert_stats.append(
                ExpertRoutingStat(
                    layer=layer,
                    expert_kind="shared",
                    expert_index=shared_index,
                    activated_count=total_tokens,
                    assignment_fraction=1.0,
                    mean_gate_probability=None,
                    load_to_mean_ratio=None,
                    is_zero_load=False,
                )
            )

        total_assignments = total_tokens * accumulator.top_k
        mean_load = total_assignments / accumulator.expert_count
        for expert_index in range(accumulator.expert_count):
            count = accumulator.activated_counts[expert_index]
            expert_stats.append(
                ExpertRoutingStat(
                    layer=layer,
                    expert_kind="routed",
                    expert_index=expert_index,
                    activated_count=count,
                    assignment_fraction=count / total_assignments,
                    mean_gate_probability=(
                        accumulator.probability_sums[expert_index] / total_tokens
                    ),
                    load_to_mean_ratio=count / mean_load,
                    is_zero_load=count == 0,
                )
            )

    return RoutingReport(
        split=split,
        split_tokens=total_tokens,
        expert_stats=tuple(expert_stats),
    )
