"""SwiGLU expert definition."""

from __future__ import annotations

from torch import Tensor, nn


class SwiGLUExpert(nn.Module):
    """One SwiGLU FFN used as a shared or routed expert.

    The module accepts hidden states of shape ``[..., D]`` and returns FFN delta
    values of the same shape. It owns no routing or residual logic.
    """

    def __init__(self, d_model: int, expert_width: int) -> None:
        super().__init__()
        # TODO(A-EXPERT): define projections and initialize parameters.
        raise NotImplementedError("TODO(A-EXPERT): implement SwiGLUExpert")

    def forward(self, hidden_states: Tensor) -> Tensor:
        # TODO(A-EXPERT): implement the SwiGLU transformation.
        raise NotImplementedError("TODO(A-EXPERT): implement SwiGLUExpert.forward")
