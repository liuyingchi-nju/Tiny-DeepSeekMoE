"""Construction boundary used later to connect core modules to the runtime."""

from __future__ import annotations

from torch import nn

from tinymoe.contracts import FeedForwardSpec
from tinymoe.core.moe_layer import DeepSeekMoE, DenseSwiGLU


def build_feed_forward(spec: FeedForwardSpec, d_model: int) -> nn.Module:
    """Build the concrete Dense or DeepSeekMoE module selected by ``spec``."""
    if spec.kind == "dense":
        return DenseSwiGLU(d_model=d_model, spec=spec)
    if spec.kind in ("routed_moe", "shared_and_routed_moe"):
        return DeepSeekMoE(d_model=d_model, spec=spec)
    raise ValueError(f"Unsupported feed-forward kind: {spec.kind!r}")
