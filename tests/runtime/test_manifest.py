"""Run manifest and registry tests; owned by B."""


def test_registry_loads_exactly_fifteen_unique_registered_runs():
    # TODO(B-TEST-MANIFEST): verify groups, seeds, configs and token budgets.
    raise NotImplementedError


def test_manifest_does_not_claim_unmeasured_metrics_or_completion():
    # TODO(B-TEST-MANIFEST): check initial planned state and required traces.
    raise NotImplementedError


def test_verification_detects_missing_hash_artifact_budget_or_terminal_state():
    # TODO(B-TEST-MANIFEST): mutate copies and assert precise problems.
    raise NotImplementedError
