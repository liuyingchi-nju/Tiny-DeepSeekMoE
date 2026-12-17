"""Packed-stream data tests; owned by C."""


def test_preparation_respects_exact_split_boundaries_counts_and_hashes():
    # TODO(C-TEST-DATA): use a tiny synthetic source and verify deterministic outputs.
    raise NotImplementedError


def test_windows_are_one_token_shifted_and_never_cross_split_boundaries():
    # TODO(C-TEST-DATA): check first, interior and last legal windows.
    raise NotImplementedError


def test_dataset_rejects_out_of_range_offsets_and_insufficient_storage():
    # TODO(C-TEST-DATA): cover truncated and invalid configurations.
    raise NotImplementedError
