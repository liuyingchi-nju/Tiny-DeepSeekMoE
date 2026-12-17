"""Backbone tests using injected fake FFNs; owned by B."""


def test_backbone_works_with_deterministic_factory_without_importing_core():
    # TODO(B-TEST-BACKBONE): verify dependency inversion and output contract.
    raise NotImplementedError


def test_changing_future_tokens_does_not_change_earlier_logits():
    # TODO(B-TEST-BACKBONE): test the causal leakage boundary.
    raise NotImplementedError


def test_block_adds_outer_residual_and_aggregates_layer_auxiliary_losses():
    # TODO(B-TEST-BACKBONE): use fake FFNs with known deltas and losses.
    raise NotImplementedError


def test_routing_intervention_reaches_every_moe_block_ffn():
    # TODO(B-TEST-BACKBONE): record injected objects through a fake factory.
    raise NotImplementedError
