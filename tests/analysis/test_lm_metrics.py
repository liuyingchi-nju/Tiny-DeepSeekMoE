"""Language-model metric tests; owned by C."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor, nn

from tinymoe.analysis.lm_metrics import evaluate_language_model
from tinymoe.contracts import BackboneOutput, RoutingTrace


class _ConstantLogitModel(nn.Module):
    """Return logits [logit0, 0]; target 1 loses softplus(-logit0)."""

    def __init__(
        self,
        *,
        auxiliary_losses: tuple[Tensor, ...] = (),
        routing_traces: tuple[RoutingTrace | None, ...] = (),
    ) -> None:
        super().__init__()
        self.auxiliary_losses = auxiliary_losses
        self.routing_traces = routing_traces
        self.grad_enabled_during_forward: list[bool] = []

    def forward(
        self,
        input_ids: Tensor,
        *,
        routing_intervention=None,
    ) -> BackboneOutput:
        assert routing_intervention is None
        self.grad_enabled_during_forward.append(torch.is_grad_enabled())
        batch, sequence = input_ids.shape
        logit0 = 1.0 if sequence == 2 else 2.0
        logits = torch.zeros((batch, sequence, 2), dtype=torch.float32)
        logits[..., 0] = logit0
        return BackboneOutput(
            logits=logits,
            auxiliary_losses=self.auxiliary_losses,
            routing_traces=self.routing_traces,
        )


def test_nll_is_token_weighted_across_unequal_batch_or_sequence_lengths():
    model = _ConstantLogitModel()
    batches = [
        (torch.tensor([[0, 1]]), torch.tensor([[1, 1]])),
        (torch.tensor([[0, 1, 0]]), torch.tensor([[1, 1, 1]])),
    ]

    result = evaluate_language_model(
        model,
        batches,
        split="validation_dev",
        device="cpu",
    )

    loss_with_logit_1 = math.log1p(math.exp(-1.0))
    loss_with_logit_2 = math.log1p(math.exp(-2.0))
    expected_nll = (2 * loss_with_logit_1 + 3 * loss_with_logit_2) / 5

    assert result.split == "validation_dev"
    assert result.tokens == 5
    assert result.nll == pytest.approx(expected_nll, rel=1e-6, abs=1e-7)
    assert result.perplexity == pytest.approx(math.exp(expected_nll), rel=1e-6)
    assert model.grad_enabled_during_forward == [False, False]
    assert model.training is False


def test_auxiliary_losses_and_routing_traces_do_not_change_reported_nll():
    batches = [
        (torch.tensor([[0, 1]]), torch.tensor([[1, 1]])),
        (torch.tensor([[0, 1, 0]]), torch.tensor([[1, 1, 1]])),
    ]
    trace = RoutingTrace(
        probabilities=torch.tensor([[0.75, 0.25], [0.5, 0.5]]),
        selected_indices=torch.tensor([[0], [0]]),
        selected_weights=torch.tensor([[0.75], [0.5]]),
    )
    with_auxiliary = _ConstantLogitModel(
        auxiliary_losses=(torch.tensor(123.0), torch.tensor(-7.5)),
        routing_traces=(trace, trace),
    )
    without_auxiliary = _ConstantLogitModel()

    plain = evaluate_language_model(
        without_auxiliary, batches, split="validation_dev", device="cpu"
    )
    noisy = evaluate_language_model(
        with_auxiliary, batches, split="validation_dev", device="cpu"
    )

    assert noisy == plain
    assert noisy.nll != pytest.approx(123.0)
