"""Routing statistics tests; owned by C."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

from tinymoe.analysis.routing_metrics import collect_routing_statistics
from tinymoe.contracts import BackboneOutput, RoutingIntervention, RoutingTrace


class _ScriptedRoutingModel(nn.Module):
    def __init__(
        self,
        outputs: list[BackboneOutput],
        *,
        shared_experts: int = 0,
    ) -> None:
        super().__init__()
        self._outputs = iter(outputs)
        self.spec = SimpleNamespace(
            feed_forward=SimpleNamespace(shared_experts=shared_experts)
        )
        self.grad_enabled: list[bool] = []

    def forward(
        self,
        input_ids: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> BackboneOutput:
        assert routing_intervention is None
        self.grad_enabled.append(torch.is_grad_enabled())
        return next(self._outputs)


def _output(
    batch: int,
    sequence: int,
    trace: RoutingTrace,
) -> BackboneOutput:
    return BackboneOutput(
        logits=torch.zeros((batch, sequence, 2)),
        auxiliary_losses=(),
        routing_traces=(trace,),
    )


def test_counts_probability_mass_and_load_ratios_match_known_trace():
    first_trace = RoutingTrace(
        probabilities=torch.tensor(
            [
                [0.60, 0.30, 0.05, 0.05],
                [0.50, 0.10, 0.40, 0.00],
                [0.10, 0.50, 0.25, 0.15],
            ],
            dtype=torch.float32,
        ),
        selected_indices=torch.tensor([[0, 1], [0, 2], [1, 2]]),
        selected_weights=torch.tensor(
            [[0.60, 0.30], [0.50, 0.40], [0.50, 0.25]],
            dtype=torch.float32,
        ),
    )
    second_trace = RoutingTrace(
        probabilities=torch.tensor([[0.10, 0.60, 0.10, 0.20]]),
        selected_indices=torch.tensor([[3, 1]]),
        selected_weights=torch.tensor([[0.20, 0.60]]),
    )
    model = _ScriptedRoutingModel(
        [_output(1, 3, first_trace), _output(1, 1, second_trace)]
    )
    batches = [
        (torch.zeros((1, 3), dtype=torch.long), torch.zeros((1, 3), dtype=torch.long)),
        (torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 1), dtype=torch.long)),
    ]

    report = collect_routing_statistics(
        model,
        batches,
        split="validation_dev",
        device="cpu",
    )

    assert report.split == "validation_dev"
    assert report.split_tokens == 4
    assert len(report.expert_stats) == 4
    stats = {
        (stat.layer, stat.expert_kind, stat.expert_index): stat
        for stat in report.expert_stats
    }
    expected = {
        0: (2, 2 / 8, (0.60 + 0.50 + 0.10 + 0.10) / 4, 1.0),
        1: (3, 3 / 8, (0.30 + 0.10 + 0.50 + 0.60) / 4, 1.5),
        2: (2, 2 / 8, (0.05 + 0.40 + 0.25 + 0.10) / 4, 1.0),
        3: (1, 1 / 8, (0.05 + 0.00 + 0.15 + 0.20) / 4, 0.5),
    }

    for expert_index, (count, fraction, probability, ratio) in expected.items():
        stat = stats[(0, "routed", expert_index)]
        assert stat.activated_count == count
        assert stat.assignment_fraction == pytest.approx(fraction)
        assert stat.mean_gate_probability == pytest.approx(probability)
        assert stat.load_to_mean_ratio == pytest.approx(ratio)
        assert stat.is_zero_load is False

    assert model.grad_enabled == [False, False]
    assert model.training is False


def test_shared_experts_are_counted_separately_and_zero_load_is_explicit():
    trace = RoutingTrace(
        probabilities=torch.tensor(
            [[0.80, 0.10, 0.10], [0.60, 0.20, 0.20]], dtype=torch.float32
        ),
        selected_indices=torch.tensor([[0], [0]]),
        selected_weights=torch.tensor([[0.80], [0.60]], dtype=torch.float32),
    )
    # The concrete backbone exposes its immutable construction spec publicly.
    model = _ScriptedRoutingModel([_output(1, 2, trace)], shared_experts=2)
    batches = [
        (torch.zeros((1, 2), dtype=torch.long), torch.zeros((1, 2), dtype=torch.long))
    ]

    report = collect_routing_statistics(
        model,
        batches,
        split="validation_test",
        device="cpu",
    )

    assert report.split_tokens == 2
    assert len(report.expert_stats) == 5
    stats = {
        (stat.expert_kind, stat.expert_index): stat for stat in report.expert_stats
    }

    for shared_index in range(2):
        stat = stats[("shared", shared_index)]
        assert stat.layer == 0
        assert stat.activated_count == 2
        assert stat.assignment_fraction == pytest.approx(1.0)
        assert stat.mean_gate_probability is None
        assert stat.load_to_mean_ratio is None
        assert stat.is_zero_load is False

    live = stats[("routed", 0)]
    assert live.activated_count == 2
    assert live.assignment_fraction == pytest.approx(1.0)
    assert live.mean_gate_probability == pytest.approx(0.70)
    assert live.load_to_mean_ratio == pytest.approx(3.0)
    assert live.is_zero_load is False

    for dead_index in (1, 2):
        dead = stats[("routed", dead_index)]
        assert dead.activated_count == 0
        assert dead.assignment_fraction == 0.0
        assert dead.mean_gate_probability == pytest.approx(0.15)
        assert dead.load_to_mean_ratio == 0.0
        assert dead.is_zero_load is True
