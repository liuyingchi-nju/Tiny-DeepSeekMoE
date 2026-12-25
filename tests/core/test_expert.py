"""Contract tests for SwiGLU experts; owned by A."""

from __future__ import annotations

import pytest
import torch

from tinymoe.core.expert import SwiGLUExpert


def test_expert_preserves_leading_shape_and_width() -> None:
    torch.manual_seed(0)
    d_model = 16
    expert_width = 32
    expert = SwiGLUExpert(d_model=d_model, expert_width=expert_width)

    # Bias-free projections: 3 matrices (gate, up, down) of size d_model * expert_width.
    assert expert.gate_proj.bias is None
    assert expert.up_proj.bias is None
    assert expert.down_proj.bias is None
    expected_params = 3 * d_model * expert_width
    actual_params = sum(p.numel() for p in expert.parameters())
    assert actual_params == expected_params

    # Rank-2 (routed token subset), rank-3 (sequence batch), and empty token subset.
    for shape in ((5, d_model), (2, 7, d_model), (0, d_model)):
        x = torch.randn(*shape)
        out = expert(x)
        assert out.shape == x.shape
        assert out.dtype == x.dtype

    with pytest.raises(ValueError):
        SwiGLUExpert(d_model=0, expert_width=16)
    with pytest.raises(ValueError):
        SwiGLUExpert(d_model=16, expert_width=-4)
    with pytest.raises(ValueError):
        expert(torch.randn(2, d_model + 1))


def test_expert_is_differentiable_for_flat_and_rank_three_inputs() -> None:
    torch.manual_seed(1)
    d_model = 12
    expert_width = 24
    expert = SwiGLUExpert(d_model=d_model, expert_width=expert_width)

    for shape in ((6, d_model), (2, 4, d_model)):
        expert.zero_grad(set_to_none=True)
        x = torch.randn(*shape, requires_grad=True)
        out = expert(x)
        loss = (out**2).mean()
        loss.backward()

        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert x.grad.abs().sum().item() > 0.0

        for name, param in expert.named_parameters():
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
            assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"
