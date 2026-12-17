"""Construction boundary used later to connect core modules to the runtime."""

from __future__ import annotations

from torch import nn

from tinymoe.contracts import FeedForwardSpec


def build_feed_forward(spec: FeedForwardSpec, d_model: int) -> nn.Module:
    """Build the concrete Dense or DeepSeekMoE module selected by ``spec``."""
    # TODO(A-FACTORY): dispatch to DenseSwiGLU or DeepSeekMoE after both exist.
    raise NotImplementedError("TODO(A-FACTORY): implement build_feed_forward")
