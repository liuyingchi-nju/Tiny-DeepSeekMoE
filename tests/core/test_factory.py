"""Core factory tests; owned by A."""

from __future__ import annotations

import pytest

from tinymoe.contracts import FeedForwardSpec
from tinymoe.core.factory import build_feed_forward
from tinymoe.core.moe_layer import DeepSeekMoE, DenseSwiGLU


def test_factory_builds_the_module_and_width_selected_by_each_spec() -> None:
    d_model = 384

    # All five frozen experiment groups from docs/01_method_specification.md.
    specs = {
        "dense": FeedForwardSpec(
            kind="dense",
            expert_width=1024,
            shared_experts=0,
            routed_experts=0,
            routed_top_k=0,
            balance_alpha=0.0,
        ),
        "standard_moe": FeedForwardSpec(
            kind="routed_moe",
            expert_width=512,
            shared_experts=0,
            routed_experts=8,
            routed_top_k=2,
            balance_alpha=0.01,
        ),
        "fine_grained_only": FeedForwardSpec(
            kind="routed_moe",
            expert_width=256,
            shared_experts=0,
            routed_experts=16,
            routed_top_k=4,
            balance_alpha=0.01,
        ),
        "deepseekmoe_full": FeedForwardSpec(
            kind="shared_and_routed_moe",
            expert_width=256,
            shared_experts=1,
            routed_experts=15,
            routed_top_k=3,
            balance_alpha=0.01,
        ),
        "deepseekmoe_no_balance": FeedForwardSpec(
            kind="shared_and_routed_moe",
            expert_width=256,
            shared_experts=1,
            routed_experts=15,
            routed_top_k=3,
            balance_alpha=0.0,
        ),
    }

    dense_mod = build_feed_forward(specs["dense"], d_model=d_model)
    assert isinstance(dense_mod, DenseSwiGLU)
    assert dense_mod.expert.expert_width == 1024
    assert sum(p.numel() for p in dense_mod.parameters()) == 3 * d_model * 1024

    for name in (
        "standard_moe",
        "fine_grained_only",
        "deepseekmoe_full",
        "deepseekmoe_no_balance",
    ):
        spec = specs[name]
        mod = build_feed_forward(spec, d_model=d_model)
        assert isinstance(mod, DeepSeekMoE), f"Expected DeepSeekMoE for {name}"
        assert len(mod.shared_experts) == spec.shared_experts
        assert len(mod.routed_experts) == spec.routed_experts
        assert mod.router.num_routed_experts == spec.routed_experts
        assert mod.router.top_k == spec.routed_top_k

        total_ffn_width = (spec.shared_experts + spec.routed_experts) * spec.expert_width
        active_ffn_width = (spec.shared_experts + spec.routed_top_k) * spec.expert_width
        assert total_ffn_width == 4096
        assert active_ffn_width == 1024

        expected_params = 3 * d_model * total_ffn_width + d_model * spec.routed_experts
        assert sum(p.numel() for p in mod.parameters()) == expected_params

    # Invalid specifications must be rejected.
    invalid_specs = [
        # Unknown kind
        FeedForwardSpec("unknown_kind", 256, 0, 0, 0, 0.0),  # type: ignore[arg-type]
        # Dense with routed experts or non-zero alpha
        FeedForwardSpec("dense", 1024, 0, 4, 2, 0.0),
        FeedForwardSpec("dense", 1024, 0, 0, 0, 0.01),
        # routed_moe with shared experts
        FeedForwardSpec("routed_moe", 256, 1, 8, 2, 0.01),
        # shared_and_routed_moe without shared experts
        FeedForwardSpec("shared_and_routed_moe", 256, 0, 15, 3, 0.01),
        # top_k > routed_experts or <= 0
        FeedForwardSpec("routed_moe", 256, 0, 4, 5, 0.01),
        FeedForwardSpec("routed_moe", 256, 0, 4, 0, 0.01),
        # Negative balance alpha
        FeedForwardSpec("shared_and_routed_moe", 256, 1, 15, 3, -0.01),
        # Non-positive expert width
        FeedForwardSpec("dense", 0, 0, 0, 0, 0.0),
    ]
    for bad_spec in invalid_specs:
        with pytest.raises(ValueError):
            build_feed_forward(bad_spec, d_model=d_model)

    with pytest.raises(ValueError):
        build_feed_forward(specs["dense"], d_model=0)
