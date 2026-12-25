"""Shared assembly tests."""

from pathlib import Path

import pytest
import torch

from tinymoe.assembly import build_model
from tinymoe.contracts import (
    BackboneOutput,
    FeedForwardSpec,
    ModelSpec,
    RoutingIntervention,
)
from tinymoe.core.moe_layer import DeepSeekMoE, DenseSwiGLU
from tinymoe.runtime.backbone import TransformerBackbone
from tinymoe.runtime.config import GROUPS, load_experiment_specs


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("group", sorted(GROUPS))
def test_assembly_uses_the_concrete_core_factory_and_runtime_backbone(group):
    specs = load_experiment_specs(
        ROOT / "configs/common.yaml",
        ROOT / "configs/groups" / f"{group}.yaml",
        pilot_learning_rate=0.0003,
    )
    with torch.device("meta"):
        model = build_model(specs.model)

    assert isinstance(model, TransformerBackbone)
    assert model.spec is specs.model
    expected_type = DenseSwiGLU if group == "dense" else DeepSeekMoE
    assert all(isinstance(block.ffn, expected_type) for block in model.blocks)
    total = sum(parameter.numel() for parameter in model.parameters())
    expected = 29_900_000 if group == "dense" else 51_000_000
    assert abs(total - expected) < 200_000


@pytest.mark.parametrize("dense", [True, False], ids=["dense", "full"])
def test_assembled_models_satisfy_the_shared_language_model_contract(dense):
    ffn = (
        FeedForwardSpec("dense", 16, 0, 0, 0, 0.0)
        if dense
        else FeedForwardSpec("shared_and_routed_moe", 4, 1, 5, 3, 0.01)
    )
    spec = ModelSpec(23, 8, 2, 2, 4, 8, 0.0, ffn)
    model = build_model(spec).eval()
    input_ids = torch.arange(10).reshape(2, 5) % spec.vocab_size

    with torch.inference_mode():
        output = model(input_ids)

    assert isinstance(output, BackboneOutput)
    assert output.logits.shape == (2, 5, 23)
    if dense:
        assert output.auxiliary_losses == ()
        assert output.routing_traces == (None, None)
        return

    assert len(output.auxiliary_losses) == 2
    assert all(loss.ndim == 0 for loss in output.auxiliary_losses)
    assert all(trace is not None for trace in output.routing_traces)
    for trace in output.routing_traces:
        assert trace.probabilities.shape == (10, 5)
        assert trace.selected_indices.shape == (10, 3)
        assert trace.selected_weights.shape == (10, 3)
        assert not trace.probabilities.requires_grad

    intervention = RoutingIntervention(disabled_top_r=1, renormalize=False)
    with torch.inference_mode():
        masked = model(input_ids, routing_intervention=intervention)
    # The first layer receives identical inputs, so masking must rerank its
    # frozen probabilities without changing them. Later layers see the changed
    # residual stream from layer zero and are only checked for valid shapes.
    original_trace = output.routing_traces[0]
    masked_trace = masked.routing_traces[0]
    original_top = original_trace.selected_indices[:, 0]
    assert torch.equal(masked_trace.probabilities, original_trace.probabilities)
    assert not (masked_trace.selected_indices == original_top[:, None]).any()
    for trace in masked.routing_traces[1:]:
        assert trace is not None
        assert trace.probabilities.shape == (10, 5)
        assert trace.selected_indices.shape == (10, 3)
