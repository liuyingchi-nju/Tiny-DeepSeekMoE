"""Expert-level balance loss interface."""

from __future__ import annotations

from torch import Tensor, nn

from tinymoe.contracts import RouterOutput


class ExpertBalanceLoss(nn.Module):
    """Compute the per-layer expert-level load-balancing objective."""

    def forward(
        self,
        router_output: RouterOutput,
        *,
        alpha: float,
    ) -> Tensor:
        # TODO(A-BALANCE): compute normalized load and probability mass terms.
        # TODO(A-BALANCE): return one scalar without detaching differentiable P_i.
        raise NotImplementedError(
            "TODO(A-BALANCE): implement ExpertBalanceLoss.forward"
        )
