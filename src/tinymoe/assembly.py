"""Integration boundary between independently owned core and runtime modules."""

from __future__ import annotations

from torch import nn

from tinymoe.contracts import ModelSpec


def build_model(spec: ModelSpec) -> nn.Module:
    """Wire ``core.factory.build_feed_forward`` into the runtime backbone.

    This function is implemented during the shared integration gate, after the
    three workstreams pass their independent tests.
    """
    # TODO(INT-ASSEMBLY): connect the concrete FFN factory and TransformerBackbone.
    # TODO(INT-ASSEMBLY): verify the returned model exposes ``LanguageModel``.
    raise NotImplementedError("TODO(INT-ASSEMBLY): implement build_model")
