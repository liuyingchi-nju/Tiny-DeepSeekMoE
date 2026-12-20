"""Routing invariant tests; owned by A."""

from __future__ import annotations

import pytest
import torch

from tinymoe.contracts import RoutingIntervention
from tinymoe.core.router import TopKRouter


def test_router_softmax_domain_is_routed_experts_only() -> None:
    torch.manual_seed(2)
    batch_size, seq_len, d_model = 3, 5, 16
    num_routed, top_k = 15, 3
    router = TopKRouter(d_model=d_model, num_routed_experts=num_routed, top_k=top_k)

    assert router.gate.bias is None
    assert router.gate.weight.shape == (num_routed, d_model)

    x = torch.randn(batch_size, seq_len, d_model)
    out = router(x)

    expected_tokens = batch_size * seq_len
    assert out.probabilities.shape == (expected_tokens, num_routed)
    assert out.probabilities.dtype == torch.float32
    assert (out.probabilities >= 0.0).all()
    assert (out.probabilities <= 1.0).all()
    assert torch.allclose(
        out.probabilities.sum(dim=-1),
        torch.ones(expected_tokens, dtype=torch.float32),
        atol=1e-6,
    )
    assert out.selected_indices.min().item() >= 0
    assert out.selected_indices.max().item() < num_routed


def test_topk_selects_exactly_k_distinct_experts_and_gathers_gate_values() -> None:
    torch.manual_seed(3)
    d_model, num_routed, top_k = 8, 6, 3
    router = TopKRouter(d_model=d_model, num_routed_experts=num_routed, top_k=top_k)

    # Set exact logits via identity-like input/weight for transparent verification.
    with torch.no_grad():
        router.gate.weight.zero_()
        # Make logits equal to the first `num_routed` features of each token.
        router.gate.weight[:, :num_routed] = torch.eye(num_routed)

    x = torch.tensor(
        [
            [0.1, 2.0, -1.0, 3.0, 0.5, 1.5, 0.0, 0.0],  # top-3: 3, 1, 5
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],   # tie-break: 0, 1, 2
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    out = router(x)

    assert out.selected_indices.shape == (2, top_k)
    assert out.selected_weights.shape == (2, top_k)

    # Exact distinct indices and deterministic tie-breaking.
    assert out.selected_indices[0].tolist() == [3, 1, 5]
    assert out.selected_indices[1].tolist() == [0, 1, 2]
    for row in out.selected_indices:
        assert len(set(row.tolist())) == top_k

    # Gate values must equal un-renormalized softmax probabilities at selected indices.
    gathered = torch.gather(out.probabilities, dim=-1, index=out.selected_indices)
    assert torch.allclose(out.selected_weights, gathered, atol=1e-7)
    assert (out.selected_weights.sum(dim=-1) < 1.0).all()

    # Non-selected positions contribute zero in sparse gate matrix.
    sparse_gates = torch.zeros_like(out.probabilities)
    sparse_gates.scatter_(1, out.selected_indices, out.selected_weights)
    non_selected_mask = torch.ones_like(out.probabilities, dtype=torch.bool)
    non_selected_mask.scatter_(1, out.selected_indices, False)
    assert (sparse_gates[non_selected_mask] == 0.0).all()

    # Gradients flow through selected_weights back to router gate weights.
    out.selected_weights.sum().backward()
    assert router.gate.weight.grad is not None
    assert router.gate.weight.grad.abs().sum().item() > 0.0


def test_intervention_disables_top_r_without_renormalizing_frozen_gates() -> None:
    d_model, num_routed, top_k = 6, 6, 2
    router = TopKRouter(d_model=d_model, num_routed_experts=num_routed, top_k=top_k)

    with torch.no_grad():
        router.gate.weight.copy_(torch.eye(num_routed))

    # Strict descending preference: 4 > 1 > 5 > 0 > 3 > 2
    x = torch.tensor(
        [
            [0.5, 2.5, -1.0, 0.0, 4.0, 1.5],
            [-0.5, 0.1, 3.0, 1.2, 0.7, 2.1],  # 2 > 5 > 3 > 4 > 1 > 0
        ],
        dtype=torch.float32,
    )
    baseline = router(x)

    # r = 0 matches default routing identically.
    r0 = router(x, routing_intervention=RoutingIntervention(disabled_top_r=0))
    assert torch.equal(r0.selected_indices, baseline.selected_indices)
    assert torch.allclose(r0.selected_weights, baseline.selected_weights, atol=1e-7)
    assert torch.allclose(r0.probabilities, baseline.probabilities, atol=1e-7)

    # Interior r values and maximum legal r = N - K = 4.
    expected_token0_order = [4, 1, 5, 0, 3, 2]
    expected_token1_order = [2, 5, 3, 4, 1, 0]
    for r in (1, 2, 3, num_routed - top_k):
        res = router(
            x,
            routing_intervention=RoutingIntervention(
                disabled_top_r=r, renormalize=False
            ),
        )
        assert res.selected_indices[0].tolist() == expected_token0_order[r : r + top_k]
        assert res.selected_indices[1].tolist() == expected_token1_order[r : r + top_k]
        # Frozen original probabilities are preserved without renormalization.
        assert torch.allclose(res.probabilities, baseline.probabilities, atol=1e-7)
        expected_weights = torch.gather(
            baseline.probabilities, dim=-1, index=res.selected_indices
        )
        assert torch.allclose(res.selected_weights, expected_weights, atol=1e-7)

    # Illegal r values are rejected.
    with pytest.raises(ValueError):
        router(x, routing_intervention=RoutingIntervention(disabled_top_r=-1))
    with pytest.raises(ValueError):
        router(
            x,
            routing_intervention=RoutingIntervention(
                disabled_top_r=num_routed - top_k + 1
            ),
        )
