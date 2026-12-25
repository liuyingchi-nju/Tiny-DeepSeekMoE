"""Expert-level balance loss interface."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from tinymoe.contracts import RouterOutput


class ExpertBalanceLoss(nn.Module):
    """Compute the per-layer expert-level load-balancing objective.

    Implements Eq. (12)-(14) of DeepSeekMoE (ACL 2024):
        f_i = (N' / (K' * M)) * sum_t 1(i in TopK_{K'}(u_t))
        P_i = (1 / M) * sum_t s_{i,t}
        L_Bal = alpha * sum_{i=1}^{N'} f_i * P_i
    """

    def forward(
        self,
        router_output: RouterOutput,
        *,
        alpha: float,
    ) -> Tensor:
        if alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")

        probabilities = router_output.probabilities
        selected_indices = router_output.selected_indices

        if probabilities.ndim != 2:
            raise ValueError(
                f"Expected router_output.probabilities of shape [M, N], "
                f"got {tuple(probabilities.shape)}"
            )
        if selected_indices.ndim != 2:
            raise ValueError(
                f"Expected router_output.selected_indices of shape [M, K], "
                f"got {tuple(selected_indices.shape)}"
            )
        if probabilities.shape[0] != selected_indices.shape[0]:
            raise ValueError(
                "Token count mismatch between probabilities "
                f"{tuple(probabilities.shape)} and selected_indices "
                f"{tuple(selected_indices.shape)}"
            )

        num_tokens, num_experts = probabilities.shape
        top_k = selected_indices.shape[1]
        if num_experts <= 0 or top_k <= 0 or top_k > num_experts:
            raise ValueError(
                f"Invalid expert/top-k dimensions: N={num_experts}, K={top_k}"
            )

        # Accumulate balance loss in FP32 per specification.
        probs_fp32 = probabilities.float()
        if num_tokens == 0:
            return probs_fp32.sum() * 0.0

        # f_i uses non-differentiable hard routing counts.
        with torch.no_grad():
            counts = torch.zeros(
                num_experts, device=probs_fp32.device, dtype=torch.float32
            )
            flat_indices = selected_indices.reshape(-1).to(dtype=torch.long)
            counts.scatter_add_(
                0,
                flat_indices,
                torch.ones_like(flat_indices, dtype=torch.float32),
            )
            load_fraction = counts * (float(num_experts) / float(top_k * num_tokens))

        # P_i retains gradient with respect to router probabilities.
        mean_probability = probs_fp32.mean(dim=0)

        return torch.sum(load_fraction * mean_probability) * float(alpha)
