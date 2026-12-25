"""Top-K routed-expert selection interface."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tinymoe.contracts import RouterOutput, RoutingIntervention


class TopKRouter(nn.Module):
    """Score routed experts and select Top-K experts for every token.

    Softmax covers routed experts only. The optional intervention is consumed
    here so analysis code can request masking through the ordinary model API.
    """

    def __init__(self, d_model: int, num_routed_experts: int, top_k: int) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_routed_experts <= 0:
            raise ValueError(
                f"num_routed_experts must be positive, got {num_routed_experts}"
            )
        if top_k <= 0 or top_k > num_routed_experts:
            raise ValueError(
                f"top_k must satisfy 1 <= top_k <= {num_routed_experts}, got {top_k}"
            )

        self.d_model = d_model
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k

        # Linear router projection covers routed experts only, without bias.
        self.gate = nn.Linear(d_model, num_routed_experts, bias=False)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.02)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> RouterOutput:
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected hidden_states with ndim >= 2 and last dimension "
                f"{self.d_model}, got shape {tuple(hidden_states.shape)}"
            )

        disabled_top_r = 0
        renormalize = False
        if routing_intervention is not None:
            disabled_top_r = routing_intervention.disabled_top_r
            renormalize = routing_intervention.renormalize
            max_disabled = self.num_routed_experts - self.top_k
            if disabled_top_r < 0 or disabled_top_r > max_disabled:
                raise ValueError(
                    f"disabled_top_r must satisfy 0 <= r <= {max_disabled} "
                    f"(N={self.num_routed_experts}, K={self.top_k}), "
                    f"got {disabled_top_r}"
                )

        flat_hidden = hidden_states.reshape(-1, self.d_model)

        # Router logits and softmax are computed in FP32 for numerical stability under AMP.
        logits = F.linear(flat_hidden.float(), self.gate.weight.float())
        probabilities = torch.softmax(logits, dim=-1)

        # Stable descending sort guarantees deterministic tie-breaking by lowest expert index.
        sorted_indices = torch.argsort(
            probabilities, dim=-1, descending=True, stable=True
        )
        selected_indices = sorted_indices[
            :, disabled_top_r : disabled_top_r + self.top_k
        ]
        selected_weights = torch.gather(probabilities, dim=-1, index=selected_indices)

        if renormalize:
            denom = selected_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            selected_weights = selected_weights / denom

        return RouterOutput(
            probabilities=probabilities,
            selected_indices=selected_indices,
            selected_weights=selected_weights,
        )
