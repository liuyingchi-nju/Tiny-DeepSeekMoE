"""Language-model metric tests; owned by C."""


def test_nll_is_token_weighted_across_unequal_batch_or_sequence_lengths():
    # TODO(C-TEST-LM): use hand-computable logits and targets.
    raise NotImplementedError


def test_auxiliary_losses_and_routing_traces_do_not_change_reported_nll():
    # TODO(C-TEST-LM): vary only auxiliary fields in a fake model.
    raise NotImplementedError
