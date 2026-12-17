"""Top-K routed-expert selection interface."""

from __future__ import annotations

from torch import Tensor, nn

from tinymoe.contracts import RouterOutput, RoutingIntervention


class TopKRouter(nn.Module):
    """Score routed experts and select Top-K experts for every token.

    Softmax covers routed experts only. The optional intervention is consumed
    here so analysis code can request masking through the ordinary model API.
    """

    def __init__(self, d_model: int, num_routed_experts: int, top_k: int) -> None:
        super().__init__()
        # TODO(A-ROUTER): create the router projection and validate dimensions.
        raise NotImplementedError("TODO(A-ROUTER): implement TopKRouter")

    def forward(
        self,
        hidden_states: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> RouterOutput:
        # TODO(A-ROUTER): compute routed-only softmax and Top-K decisions.
        # TODO(A-ROUTER): apply optional highest-probability expert masking.
        raise NotImplementedError("TODO(A-ROUTER): implement TopKRouter.forward")
