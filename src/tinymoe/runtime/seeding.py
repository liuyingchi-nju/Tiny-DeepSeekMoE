"""Repeatable RNG streams. CUDA scatter reductions can still vary by backend."""

import random

import numpy as np
import torch


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_data_worker(worker_id: int) -> None:
    # DataLoader already includes the worker ID in each worker's torch seed.
    info = torch.utils.data.get_worker_info()
    seed = info.seed if info is not None else torch.initial_seed() + worker_id
    random.seed(seed)
    np.random.seed(seed % 2**32)
