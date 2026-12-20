"""Dense and DeepSeekMoE component tests; owned by A."""

from __future__ import annotations

import torch

from tinymoe.contracts import FeedForwardSpec, RoutingIntervention
from tinymoe.core.moe_layer import DeepSeekMoE, DenseSwiGLU


def test_dense_returns_delta_without_auxiliary_loss_or_routing() -> None:
    torch.manual_seed(10)
    d_model = 16
    spec = FeedForwardSpec(
        kind="dense",
        expert_width=32,
        shared_experts=0,
        routed_experts=0,
        routed_top_k=0,
        balance_alpha=0.0,
    )
    layer = DenseSwiGLU(d_model=d_model, spec=spec)
    x = torch.randn(2, 5, d_model, requires_grad=True)

    out = layer(x)
    assert out.hidden_states.shape == x.shape
    assert out.auxiliary_loss is None
    assert out.routing is None
    assert torch.allclose(out.hidden_states, layer.expert(x), atol=1e-6)

    out.hidden_states.pow(2).mean().backward()
    assert x.grad is not None
    assert x.grad.abs().sum().item() > 0.0


def test_full_layer_combines_shared_and_sparse_routed_contributions() -> None:
    torch.manual_seed(11)
    d_model = 4
    spec = FeedForwardSpec(
        kind="shared_and_routed_moe",
        expert_width=4,
        shared_experts=1,
        routed_experts=4,
        routed_top_k=2,
        balance_alpha=0.01,
    )
    layer = DeepSeekMoE(d_model=d_model, spec=spec)

    # Set deterministic router weights so token 0 selects experts (0, 2) and token 1 selects (1, 3).
    with torch.no_grad():
        layer.router.gate.weight.copy_(torch.eye(d_model))

    x = torch.tensor(
        [
            [
                [3.0, -2.0, 1.5, -1.0],  # routed ranking: 0 > 2 > 3 > 1 -> top-2: (0, 2)
                [-1.0, 2.5, -2.0, 1.0],  # routed ranking: 1 > 3 > 0 > 2 -> top-2: (1, 3)
            ]
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    out = layer(x)
    assert out.routing is not None
    assert out.routing.selected_indices.tolist() == [[0, 2], [1, 3]]

    # Manually compute shared + gated routed aggregation without outer residual.
    flat_x = x.reshape(-1, d_model)
    probs = torch.softmax(flat_x, dim=-1)
    shared_out = layer.shared_experts[0](flat_x)
    expected_t0 = (
        shared_out[0]
        + probs[0, 0] * layer.routed_experts[0](flat_x[0:1])[0]
        + probs[0, 2] * layer.routed_experts[2](flat_x[0:1])[0]
    )
    expected_t1 = (
        shared_out[1]
        + probs[1, 1] * layer.routed_experts[1](flat_x[1:2])[0]
        + probs[1, 3] * layer.routed_experts[3](flat_x[1:2])[0]
    )
    expected = torch.stack([expected_t0, expected_t1], dim=0).reshape_as(x)
    assert torch.allclose(out.hidden_states, expected, atol=1e-6)

    # Verify RoutingIntervention disables top-1 routed expert while keeping shared expert active
    # and gate values un-renormalized.
    intervened = layer(x, routing_intervention=RoutingIntervention(disabled_top_r=1))
    assert intervened.routing is not None
    assert intervened.routing.selected_indices.tolist() == [[2, 3], [3, 0]]
    expected_int_t0 = (
        shared_out[0]
        + probs[0, 2] * layer.routed_experts[2](flat_x[0:1])[0]
        + probs[0, 3] * layer.routed_experts[3](flat_x[0:1])[0]
    )
    expected_int_t1 = (
        shared_out[1]
        + probs[1, 3] * layer.routed_experts[3](flat_x[1:2])[0]
        + probs[1, 0] * layer.routed_experts[0](flat_x[1:2])[0]
    )
    expected_int = torch.stack([expected_int_t0, expected_int_t1], dim=0).reshape_as(x)
    assert torch.allclose(intervened.hidden_states, expected_int, atol=1e-6)

    # Verify gradients reach shared expert, router, and all selected routed experts.
    total_loss = out.hidden_states.pow(2).mean() + out.auxiliary_loss
    total_loss.backward()
    assert layer.router.gate.weight.grad is not None
    assert layer.router.gate.weight.grad.abs().sum().item() > 0.0
    for param in layer.shared_experts[0].parameters():
        assert param.grad is not None and param.grad.abs().sum().item() > 0.0
    for expert in layer.routed_experts:
        assert any(
            p.grad is not None and p.grad.abs().sum().item() > 0.0
            for p in expert.parameters()
        )


def test_layer_emits_auxiliary_loss_only_when_enabled_and_traces_are_detached() -> None:
    torch.manual_seed(12)
    d_model = 16
    x = torch.randn(2, 6, d_model, requires_grad=True)

    full_spec = FeedForwardSpec(
        kind="shared_and_routed_moe",
        expert_width=8,
        shared_experts=1,
        routed_experts=7,
        routed_top_k=2,
        balance_alpha=0.01,
    )
    no_bal_spec = FeedForwardSpec(
        kind="shared_and_routed_moe",
        expert_width=8,
        shared_experts=1,
        routed_experts=7,
        routed_top_k=2,
        balance_alpha=0.0,
    )
    dense_spec = FeedForwardSpec(
        kind="dense",
        expert_width=24,
        shared_experts=0,
        routed_experts=0,
        routed_top_k=0,
        balance_alpha=0.0,
    )

    full_out = DeepSeekMoE(d_model, full_spec)(x)
    no_bal_out = DeepSeekMoE(d_model, no_bal_spec)(x)
    dense_out = DenseSwiGLU(d_model, dense_spec)(x)

    # Enabled balance loss: scalar FP32 tensor with grad; detached routing trace.
    assert full_out.auxiliary_loss is not None
    assert full_out.auxiliary_loss.ndim == 0
    assert full_out.auxiliary_loss.dtype == torch.float32
    assert full_out.auxiliary_loss.requires_grad
    assert full_out.routing is not None
    assert not full_out.routing.probabilities.requires_grad
    assert not full_out.routing.selected_indices.requires_grad
    assert not full_out.routing.selected_weights.requires_grad
    assert full_out.routing.probabilities.grad_fn is None
    assert full_out.routing.selected_weights.grad_fn is None

    # No-balance group: auxiliary_loss is None, routing trace still emitted and detached.
    assert no_bal_out.auxiliary_loss is None
    assert no_bal_out.routing is not None
    assert not no_bal_out.routing.probabilities.requires_grad
    assert not no_bal_out.routing.selected_weights.requires_grad

    # Dense control: neither auxiliary_loss nor routing.
    assert dense_out.auxiliary_loss is None
    assert dense_out.routing is None

    # FP16 input keeps router probabilities & auxiliary_loss in FP32 while returning FP16 delta.
    full_fp16 = DeepSeekMoE(d_model, full_spec).half()
    x_fp16 = torch.randn(2, 4, d_model, dtype=torch.float16)
    out_fp16 = full_fp16(x_fp16)
    assert out_fp16.hidden_states.dtype == torch.float16
    assert out_fp16.auxiliary_loss is not None
    assert out_fp16.auxiliary_loss.dtype == torch.float32
    assert out_fp16.routing is not None
    assert out_fp16.routing.probabilities.dtype == torch.float32


def test_outer_residual_is_not_added_inside_ffn_or_moe_layer() -> None:
    torch.manual_seed(13)
    d_model = 12
    x = torch.randn(2, 4, d_model) + 5.0

    dense = DenseSwiGLU(
        d_model=d_model,
        spec=FeedForwardSpec(
            kind="dense",
            expert_width=16,
            shared_experts=0,
            routed_experts=0,
            routed_top_k=0,
            balance_alpha=0.0,
        ),
    )
    moe = DeepSeekMoE(
        d_model=d_model,
        spec=FeedForwardSpec(
            kind="shared_and_routed_moe",
            expert_width=8,
            shared_experts=1,
            routed_experts=5,
            routed_top_k=2,
            balance_alpha=0.01,
        ),
    )

    # Zeroing down_proj makes every expert emit exact zeros; output must remain exact zero
    # rather than returning x (confirming no outer residual is added).
    with torch.no_grad():
        dense.expert.down_proj.weight.zero_()
        for exp in list(moe.shared_experts) + list(moe.routed_experts):
            exp.down_proj.weight.zero_()

    dense_out = dense(x)
    moe_out = moe(x)
    assert torch.equal(dense_out.hidden_states, torch.zeros_like(x))
    assert torch.equal(moe_out.hidden_states, torch.zeros_like(x))
