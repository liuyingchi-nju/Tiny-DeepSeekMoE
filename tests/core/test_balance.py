"""Expert balance loss tests; owned by A."""

from __future__ import annotations

import pytest
import torch

from tinymoe.contracts import RouterOutput
from tinymoe.core.balance import ExpertBalanceLoss


def test_uniform_probabilities_and_balanced_counts_give_alpha() -> None:
    loss_fn = ExpertBalanceLoss()

    # 8 tokens, 4 routed experts, top-2 -> each expert selected 4 times (f_i = 1).
    num_tokens, num_experts, top_k = 8, 4, 2
    probs = torch.full((num_tokens, num_experts), 1.0 / num_experts, dtype=torch.float32)
    indices = torch.tensor(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [0, 2],
            [1, 3],
            [2, 0],
            [3, 1],
        ],
        dtype=torch.long,
    )
    router_out = RouterOutput(
        probabilities=probs,
        selected_indices=indices,
        selected_weights=torch.gather(probs, dim=-1, index=indices),
    )

    for alpha in (0.01, 0.25, 0.0):
        loss = loss_fn(router_out, alpha=alpha)
        assert loss.ndim == 0
        assert loss.dtype == torch.float32
        assert torch.isclose(loss, torch.tensor(alpha, dtype=torch.float32), atol=1e-6)

    # Complete collapse onto expert 0 (top-1, P_0 = 1) should yield alpha * N.
    collapsed_probs = torch.zeros((num_tokens, num_experts), dtype=torch.float32)
    collapsed_probs[:, 0] = 1.0
    collapsed_indices = torch.zeros((num_tokens, 1), dtype=torch.long)
    collapsed_out = RouterOutput(
        probabilities=collapsed_probs,
        selected_indices=collapsed_indices,
        selected_weights=torch.ones((num_tokens, 1), dtype=torch.float32),
    )
    alpha = 0.01
    collapsed_loss = loss_fn(collapsed_out, alpha=alpha)
    assert torch.isclose(
        collapsed_loss,
        torch.tensor(alpha * num_experts, dtype=torch.float32),
        atol=1e-6,
    )
    assert collapsed_loss.item() > alpha

    with pytest.raises(ValueError):
        loss_fn(router_out, alpha=-0.01)


def test_probability_branch_carries_gradient_while_counts_do_not() -> None:
    loss_fn = ExpertBalanceLoss()
    alpha = 0.05
    num_tokens, num_experts, top_k = 4, 3, 1

    # Unbalanced counts: expert 0 chosen 3 times, expert 1 chosen 1 time, expert 2 chosen 0 times.
    # f = (3 / (1 * 4)) * [3, 1, 0] = [2.25, 0.75, 0.0]
    logits = torch.tensor(
        [
            [2.0, 0.1, -1.0],
            [1.5, 0.2, -0.5],
            [1.0, 0.3, -0.2],
            [0.2, 1.8, -0.4],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    probs = torch.softmax(logits, dim=-1)
    probs.retain_grad()
    indices = torch.tensor([[0], [0], [0], [1]], dtype=torch.long)
    # Keep selected_weights detached to verify loss only differentiates via probabilities.
    router_out = RouterOutput(
        probabilities=probs,
        selected_indices=indices,
        selected_weights=torch.gather(probs.detach(), dim=-1, index=indices),
    )

    loss = loss_fn(router_out, alpha=alpha)
    loss.backward()

    assert probs.grad is not None
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    # Exact analytic gradient w.r.t. probabilities[t, i] is alpha * f_i / M.
    expected_f = torch.tensor([2.25, 0.75, 0.0], dtype=torch.float32)
    expected_prob_grad = (alpha * expected_f / num_tokens).unsqueeze(0).expand_as(probs)
    assert torch.allclose(probs.grad, expected_prob_grad, atol=1e-6)
    # Expert 2 has zero count, so f_2 == 0 and dL/dP_2 == 0.
    assert torch.allclose(probs.grad[:, 2], torch.zeros(num_tokens), atol=1e-7)
