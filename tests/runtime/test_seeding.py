import random

import numpy as np
import torch

from tinymoe.runtime.seeding import seed_data_worker, set_global_seeds


def test_same_seed_reproduces_declared_operations_and_different_seed_changes_them():
    def draw(seed, worker):
        set_global_seeds(seed)
        first = random.random(), np.random.rand(), torch.rand(1).item()
        seed_data_worker(worker)
        return first, (random.random(), np.random.rand())

    assert draw(1337, 1) == draw(1337, 1)
    assert all(a != b for a, b in zip(draw(1337, 1)[0], draw(2025, 1)[0]))
    assert draw(1337, 1)[1] != draw(1337, 2)[1]
