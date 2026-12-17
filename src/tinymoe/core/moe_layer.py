"""Dense and DeepSeekMoE FFN component interfaces."""

from __future__ import annotations

from torch import Tensor, nn

from tinymoe.contracts import FFNOutput, FeedForwardSpec, RoutingIntervention


class DenseSwiGLU(nn.Module):
    """Dense control implementing the same outer interface as the MoE layer."""

    def __init__(self, d_model: int, spec: FeedForwardSpec) -> None:
        super().__init__()
        # TODO(A-DENSE): validate the Dense spec and create its dense-only FFN.
        raise NotImplementedError("TODO(A-DENSE): implement DenseSwiGLU")

    def forward(
        self,
        hidden_states: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> FFNOutput:
        # TODO(A-DENSE): return the FFN delta, no auxiliary loss and no routing.
        raise NotImplementedError("TODO(A-DENSE): implement DenseSwiGLU.forward")


class DeepSeekMoE(nn.Module):
    """Independent implementation boundary for the target MoE component.

    The module owns shared experts, routed experts, routing, balanced gated
    aggregation and routing diagnostics. The outer residual is added by the
    backbone block.
    """

    def __init__(self, d_model: int, spec: FeedForwardSpec) -> None:
        super().__init__()
        # TODO(A-MOE): validate the MoE spec and create owned submodules.
        raise NotImplementedError("TODO(A-MOE): implement DeepSeekMoE")

    def forward(
        self,
        hidden_states: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> FFNOutput:
        # TODO(A-MOE): combine always-on shared experts and sparse routed experts.
        # TODO(A-MOE): compute optional balance loss and detached tracing facts.
        raise NotImplementedError("TODO(A-MOE): implement DeepSeekMoE.forward")
