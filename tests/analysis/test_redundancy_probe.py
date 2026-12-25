"""Frozen-model masking probe tests; owned by C."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tinymoe.analysis.redundancy_probe import run_masking_probe
from tinymoe.contracts import BackboneOutput, RoutingIntervention, RoutingTrace


class _ProbeModel(nn.Module):
    """Known NLL = softplus(r) with four routed experts and Top-2."""

    def __init__(self, *, mutate_parameter: bool = False) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(3.0))
        self.mutate_parameter = mutate_parameter
        self.interventions: list[RoutingIntervention | None] = []
        self.grad_enabled: list[bool] = []

    def forward(
        self,
        input_ids: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> BackboneOutput:
        self.interventions.append(routing_intervention)
        self.grad_enabled.append(torch.is_grad_enabled())
        disabled = 0 if routing_intervention is None else routing_intervention.disabled_top_r
        batch, sequence = input_ids.shape
        tokens = batch * sequence

        logits = torch.zeros((batch, sequence, 2), dtype=torch.float32)
        logits[..., 1] = -float(disabled)
        trace = RoutingTrace(
            probabilities=torch.full((tokens, 4), 0.25),
            selected_indices=torch.tensor([[0, 1]]).expand(tokens, -1),
            selected_weights=torch.full((tokens, 2), 0.25),
        )
        output = BackboneOutput(
            logits=logits,
            auxiliary_losses=(),
            routing_traces=(trace,),
        )

        if self.mutate_parameter:
            with torch.no_grad():
                self.anchor.add_(1.0)
        return output


def test_probe_uses_public_intervention_without_renormalization():
    model = _ProbeModel()
    before = model.anchor.detach().clone()
    batches = [
        (torch.tensor([[0, 1]]), torch.tensor([[1, 1]])),
    ]

    records = run_masking_probe(
        model,
        batches,
        disabled_top_r_values=[0, 1, 2],
        split="validation_test",
        device="cpu",
    )

    assert [record.disabled_top_r for record in records] == [0, 1, 2]
    assert len(model.interventions) == 3
    for expected_r, intervention in enumerate(model.interventions):
        assert isinstance(intervention, RoutingIntervention)
        assert intervention.disabled_top_r == expected_r
        assert intervention.renormalize is False

    expected_nll = [F.softplus(torch.tensor(float(r))).item() for r in range(3)]
    for record, expected in zip(records, expected_nll, strict=True):
        assert record.routed_experts_before == 4
        assert record.top_k_routed == 2
        assert record.remaining_routed == 4 - record.disabled_top_r
        assert record.disabled_fraction == pytest.approx(record.disabled_top_r / 4)
        assert record.nll == pytest.approx(expected, rel=1e-6)
        assert record.delta_nll_from_r0 == pytest.approx(expected - expected_nll[0])

    assert records[0].delta_nll_from_r0 == 0.0
    assert model.grad_enabled == [False, False, False]
    assert model.training is False
    assert torch.equal(model.anchor.detach(), before)


def test_r_zero_delta_is_zero_and_invalid_r_or_parameter_updates_are_rejected():
    batches = [
        (torch.tensor([[0, 1]]), torch.tensor([[1, 1]])),
    ]

    for invalid_values in ([-1], [3], [0, 3]):
        model = _ProbeModel()
        with pytest.raises(ValueError):
            run_masking_probe(
                model,
                batches,
                disabled_top_r_values=invalid_values,
                split="validation_dev",
                device="cpu",
            )

    mutating = _ProbeModel(mutate_parameter=True)
    before = mutating.anchor.detach().clone()
    with pytest.raises(RuntimeError):
        run_masking_probe(
            mutating,
            batches,
            disabled_top_r_values=[0, 1],
            split="validation_dev",
            device="cpu",
        )
    assert not torch.equal(mutating.anchor.detach(), before)
