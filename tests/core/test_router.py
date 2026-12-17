"""Routing invariant tests; owned by A."""


def test_router_softmax_domain_is_routed_experts_only():
    # TODO(A-TEST-ROUTER): check probability shape, normalization and no shared index.
    raise NotImplementedError


def test_topk_selects_exactly_k_distinct_experts_and_gathers_gate_values():
    # TODO(A-TEST-ROUTER): check indices, weights and zero non-selected contribution.
    raise NotImplementedError


def test_intervention_disables_top_r_without_renormalizing_frozen_gates():
    # TODO(A-TEST-ROUTER): check r=0, interior values and maximum legal r.
    raise NotImplementedError
