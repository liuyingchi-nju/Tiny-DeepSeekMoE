"""Integration boundary between independently owned core and runtime modules."""

from __future__ import annotations

from torch import nn

from tinymoe.core.factory import build_feed_forward
from tinymoe.contracts import ModelSpec
from tinymoe.runtime.backbone import TransformerBackbone


def build_model(spec: ModelSpec) -> nn.Module:
    """Wire ``core.factory.build_feed_forward`` into the runtime backbone.

    The returned backbone owns the public ``spec`` attribute required by routing
    analysis and implements the shared ``LanguageModel`` forward contract.
    """
    if not isinstance(spec, ModelSpec):
        raise TypeError("build_model expects a ModelSpec")
    return TransformerBackbone(spec, build_feed_forward)
