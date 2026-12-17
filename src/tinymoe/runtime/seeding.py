"""Deterministic seed-control interfaces."""

from __future__ import annotations


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy and PyTorch and record any determinism limitations."""
    # TODO(B-SEED): set library seeds and document backend-specific settings.
    raise NotImplementedError("TODO(B-SEED): implement set_global_seeds")


def seed_data_worker(worker_id: int) -> None:
    """Derive a worker seed from the configured run seed."""
    # TODO(B-SEED): implement deterministic worker seeding if multiprocessing is used.
    raise NotImplementedError("TODO(B-SEED): implement seed_data_worker")
