"""Dense and DeepSeekMoE component tests; owned by A."""


def test_dense_returns_delta_without_auxiliary_loss_or_routing():
    # TODO(A-TEST-MOE): check dense output contract and absence of MoE facts.
    raise NotImplementedError


def test_full_layer_combines_shared_and_sparse_routed_contributions():
    # TODO(A-TEST-MOE): use controlled expert weights to verify exact aggregation.
    raise NotImplementedError


def test_layer_emits_auxiliary_loss_only_when_enabled_and_traces_are_detached():
    # TODO(A-TEST-MOE): compare enabled, alpha-zero and dense variants.
    raise NotImplementedError


def test_outer_residual_is_not_added_inside_ffn_or_moe_layer():
    # TODO(A-TEST-MOE): ensure residual ownership stays in the backbone block.
    raise NotImplementedError
