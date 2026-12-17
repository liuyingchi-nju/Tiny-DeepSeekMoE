"""Transformer backbone interfaces that consume an injected FFN factory."""

from __future__ import annotations

from torch import Tensor, nn

from tinymoe.contracts import (
    BackboneOutput,
    FeedForwardFactory,
    ModelSpec,
    RoutingIntervention,
    RoutingTrace,
)


class TransformerBlock(nn.Module):
    """One pre-normalized causal Transformer block with an injected FFN."""

    def __init__(
        self,
        spec: ModelSpec,
        layer_index: int,
        build_feed_forward: FeedForwardFactory,
    ) -> None:
        super().__init__()
        # TODO(B-BLOCK): construct pre-norm attention and the injected FFN.
        raise NotImplementedError("TODO(B-BLOCK): implement TransformerBlock")

    def forward(
        self,
        hidden_states: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> tuple[Tensor, Tensor | None, RoutingTrace | None]:
        # TODO(B-BLOCK): run causal attention and FFN residuals and pass through
        # the optional routing intervention. Return hidden states and layer facts.
        raise NotImplementedError("TODO(B-BLOCK): implement TransformerBlock.forward")


class TransformerBackbone(nn.Module):
    """Tiny GPT-style backbone implementing the shared ``LanguageModel`` protocol."""

    def __init__(
        self,
        spec: ModelSpec,
        build_feed_forward: FeedForwardFactory,
    ) -> None:
        super().__init__()
        # TODO(B-BACKBONE): create embeddings, Transformer blocks and tied output.
        raise NotImplementedError("TODO(B-BACKBONE): implement TransformerBackbone")

    def forward(
        self,
        input_ids: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> BackboneOutput:
        # TODO(B-BACKBONE): run the blocks and collect logits, per-layer auxiliary
        # losses and routing traces without changing the core FFN contract.
        raise NotImplementedError("TODO(B-BACKBONE): implement TransformerBackbone.forward")
