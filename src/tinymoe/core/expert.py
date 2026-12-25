"""SwiGLU expert definition."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SwiGLUExpert(nn.Module):
    """One SwiGLU FFN used as a shared or routed expert.

    The module accepts hidden states of shape ``[..., D]`` and returns FFN delta
    values of the same shape. It owns no routing or residual logic.
    """

    def __init__(self, d_model: int, expert_width: int) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if expert_width <= 0:
            raise ValueError(f"expert_width must be positive, got {expert_width}")

        self.d_model = d_model
        self.expert_width = expert_width

        # Per docs/01_method_specification.md, all linear projections use bias=False.
        self.gate_proj = nn.Linear(d_model, expert_width, bias=False)
        self.up_proj = nn.Linear(d_model, expert_width, bias=False)
        self.down_proj = nn.Linear(expert_width, d_model, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for proj in (self.gate_proj, self.up_proj, self.down_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)

    def forward(self, hidden_states: Tensor) -> Tensor:
        if hidden_states.ndim < 1 or hidden_states.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected hidden_states with last dimension {self.d_model}, "
                f"got shape {tuple(hidden_states.shape)}"
            )
        # PyTorch 2.0 does not provide CPU half linear kernels. Keep the GPU AMP
        # path unchanged and use FP32 internally for CPU half/bfloat16 inputs.
        if hidden_states.device.type == "cpu" and hidden_states.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            original_dtype = hidden_states.dtype
            hidden_states = hidden_states.float()
            gate = self.gate_proj
            up = self.up_proj
            down = self.down_proj
            gated = F.silu(F.linear(hidden_states, gate.weight.float())) * F.linear(
                hidden_states, up.weight.float()
            )
            return F.linear(gated, down.weight.float()).to(original_dtype)
        gated = F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        return self.down_proj(gated)
