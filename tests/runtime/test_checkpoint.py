"""Checkpoint tests; owned by B."""


def test_checkpoint_round_trip_restores_model_optimizer_scaler_and_metadata():
    # TODO(B-TEST-CHECKPOINT): compare state after save/load on CPU tensors.
    raise NotImplementedError


def test_checkpoint_rejects_incompatible_identity_or_corrupt_payload():
    # TODO(B-TEST-CHECKPOINT): check clear failures without partial overwrite.
    raise NotImplementedError
