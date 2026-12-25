"""Dense and DeepSeekMoE FFN component interfaces."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from tinymoe.contracts import (
    FFNOutput,
    FeedForwardSpec,
    RoutingIntervention,
    RoutingTrace,
)
from tinymoe.core.balance import ExpertBalanceLoss
from tinymoe.core.expert import SwiGLUExpert
from tinymoe.core.router import TopKRouter


class DenseSwiGLU(nn.Module):
    """Dense control implementing the same outer interface as the MoE layer."""

    def __init__(self, d_model: int, spec: FeedForwardSpec) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if spec.kind != "dense":
            raise ValueError(
                f"DenseSwiGLU requires spec.kind == 'dense', got {spec.kind!r}"
            )
        if spec.expert_width <= 0:
            raise ValueError(
                f"DenseSwiGLU requires positive expert_width, got {spec.expert_width}"
            )
        if (
            spec.shared_experts != 0
            or spec.routed_experts != 0
            or spec.routed_top_k != 0
        ):
            raise ValueError(
                "DenseSwiGLU requires shared_experts=0, routed_experts=0, and "
                f"routed_top_k=0; got ({spec.shared_experts}, "
                f"{spec.routed_experts}, {spec.routed_top_k})"
            )
        if spec.balance_alpha != 0.0:
            raise ValueError(
                f"DenseSwiGLU requires balance_alpha == 0.0, got {spec.balance_alpha}"
            )

        self.d_model = d_model
        self.spec = spec
        self.expert = SwiGLUExpert(d_model=d_model, expert_width=spec.expert_width)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> FFNOutput:
        # Dense has no routed experts and adds no outer residual.
        _ = routing_intervention
        delta = self.expert(hidden_states)
        return FFNOutput(hidden_states=delta, auxiliary_loss=None, routing=None)


class DeepSeekMoE(nn.Module):
    """Independent implementation boundary for the target MoE component.

    The module owns shared experts, routed experts, routing, balanced gated
    aggregation and routing diagnostics. The outer residual is added by the
    backbone block.
    """

    def __init__(self, d_model: int, spec: FeedForwardSpec) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if spec.expert_width <= 0:
            raise ValueError(
                f"DeepSeekMoE requires positive expert_width, got {spec.expert_width}"
            )
        if spec.balance_alpha < 0.0:
            raise ValueError(
                f"balance_alpha must be non-negative, got {spec.balance_alpha}"
            )

        if spec.kind == "routed_moe":
            if spec.shared_experts != 0:
                raise ValueError(
                    "routed_moe requires shared_experts == 0, "
                    f"got {spec.shared_experts}"
                )
        elif spec.kind == "shared_and_routed_moe":
            if spec.shared_experts <= 0:
                raise ValueError(
                    "shared_and_routed_moe requires shared_experts >= 1, "
                    f"got {spec.shared_experts}"
                )
        else:
            raise ValueError(
                "DeepSeekMoE requires spec.kind in "
                "('routed_moe', 'shared_and_routed_moe'), "
                f"got {spec.kind!r}"
            )

        if spec.routed_experts <= 0:
            raise ValueError(
                f"routed_experts must be positive, got {spec.routed_experts}"
            )
        if spec.routed_top_k <= 0 or spec.routed_top_k > spec.routed_experts:
            raise ValueError(
                f"routed_top_k must satisfy 1 <= K <= {spec.routed_experts}, "
                f"got {spec.routed_top_k}"
            )

        self.d_model = d_model
        self.spec = spec

        self.shared_experts = nn.ModuleList(
            [
                SwiGLUExpert(d_model=d_model, expert_width=spec.expert_width)
                for _ in range(spec.shared_experts)
            ]
        )
        self.routed_experts = nn.ModuleList(
            [
                SwiGLUExpert(d_model=d_model, expert_width=spec.expert_width)
                for _ in range(spec.routed_experts)
            ]
        )
        self.router = TopKRouter(
            d_model=d_model,
            num_routed_experts=spec.routed_experts,
            top_k=spec.routed_top_k,
        )
        self.balance_loss = ExpertBalanceLoss()

    def forward(
        self,
        hidden_states: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> FFNOutput:
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected hidden_states with ndim >= 2 and last dimension "
                f"{self.d_model}, got shape {tuple(hidden_states.shape)}"
            )

        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        accum_dtype = (
            torch.float32
            if orig_dtype in (torch.float16, torch.bfloat16)
            else orig_dtype
        )

        flat_hidden = hidden_states.reshape(-1, self.d_model)
        router_output = self.router(
            flat_hidden, routing_intervention=routing_intervention
        )

        # Sparse routed-expert aggregation: only dispatch tokens assigned to each expert.
        total_delta = torch.zeros(
            flat_hidden.shape, device=flat_hidden.device, dtype=accum_dtype
        )
        selected_indices = router_output.selected_indices
        selected_weights = router_output.selected_weights

        for expert_idx, expert in enumerate(self.routed_experts):
            mask = selected_indices == expert_idx
            if not mask.any():
                continue
            token_pos, slot_pos = torch.nonzero(mask, as_tuple=True)
            expert_input = flat_hidden.index_select(0, token_pos)
            expert_output = expert(expert_input).to(dtype=accum_dtype)
            gate_weights = selected_weights[token_pos, slot_pos].to(
                dtype=accum_dtype
            ).unsqueeze(-1)
            total_delta.index_add_(0, token_pos, expert_output * gate_weights)

        # Always-on shared experts: never gated and never disabled by routing intervention.
        for shared_expert in self.shared_experts:
            total_delta = total_delta + shared_expert(flat_hidden).to(dtype=accum_dtype)

        delta = total_delta.to(dtype=orig_dtype).reshape(orig_shape)

        auxiliary_loss: Tensor | None = None
        if self.spec.balance_alpha > 0.0:
            auxiliary_loss = self.balance_loss(
                router_output, alpha=self.spec.balance_alpha
            )

        routing_trace = RoutingTrace(
            probabilities=router_output.probabilities.detach(),
            selected_indices=router_output.selected_indices.detach(),
            selected_weights=router_output.selected_weights.detach(),
        )

        return FFNOutput(
            hidden_states=delta,
            auxiliary_loss=auxiliary_loss,
            routing=routing_trace,
        )
