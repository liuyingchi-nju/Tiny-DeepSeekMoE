"""Frozen data contracts shared by the three implementation workstreams.

This module defines types and protocols only. It must not import concrete
modules from ``core``, ``runtime``, or ``analysis``. Changes to these contracts
require agreement from all three owners and an entry in ``docs/decision_log.md``.

Tensor shape conventions:

* ``B``: batch size.
* ``T``: sequence length.
* ``M``: number of flattened token positions, normally ``B * T``.
* ``D``: model hidden width.
* ``N``: number of routed experts.
* ``K``: number of routed experts selected per token.
* ``V``: vocabulary size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from torch import Tensor, nn


FFNKind = Literal["dense", "routed_moe", "shared_and_routed_moe"]


@dataclass(frozen=True, slots=True)
class FeedForwardSpec:
    """Configuration of the component that replaces a Transformer FFN."""

    kind: FFNKind
    expert_width: int
    shared_experts: int
    routed_experts: int
    routed_top_k: int
    balance_alpha: float


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Backbone and FFN configuration needed to construct one model."""

    vocab_size: int
    d_model: int
    num_layers: int
    num_attention_heads: int
    head_dim: int
    context_length: int
    dropout: float
    feed_forward: FeedForwardSpec


@dataclass(frozen=True, slots=True)
class RoutingIntervention:
    """Inference-only modification applied to router selection.

    ``disabled_top_r`` removes the per-token highest-probability routed experts
    before replacement experts are selected. Shared experts are never disabled.
    The frozen project protocol uses original, un-renormalized gate values.
    """

    disabled_top_r: int = 0
    renormalize: bool = False


@dataclass(slots=True)
class RouterOutput:
    """Differentiable router result consumed by the balance loss and MoE layer.

    Shapes:
    * ``probabilities``: ``[M, N]`` over routed experts only.
    * ``selected_indices``: ``[M, K]`` expert indices.
    * ``selected_weights``: ``[M, K]`` gate values copied from probabilities.
    """

    probabilities: Tensor
    selected_indices: Tensor
    selected_weights: Tensor


@dataclass(slots=True)
class RoutingTrace:
    """Detached routing facts retained for evaluation and diagnostics.

    All tensors must be detached and must not participate in the training graph.

    Shapes:
    * ``probabilities``: ``[M, N]``.
    * ``selected_indices``: ``[M, K]``.
    * ``selected_weights``: ``[M, K]``.
    """

    probabilities: Tensor
    selected_indices: Tensor
    selected_weights: Tensor


@dataclass(slots=True)
class FFNOutput:
    """Result of a Dense FFN or MoE FFN transformation.

    ``hidden_states`` is the FFN delta with the same leading shape as the input;
    the outer Transformer residual is added by ``TransformerBlock``.

    ``auxiliary_loss`` is a scalar tensor for an enabled balance loss. It is
    ``None`` for Dense FFN and for the No Balance group. ``routing`` is present
    for every MoE group, including the No Balance group, and is ``None`` for
    Dense FFN.
    """

    hidden_states: Tensor
    auxiliary_loss: Tensor | None
    routing: RoutingTrace | None


@dataclass(slots=True)
class BackboneOutput:
    """Result returned by a complete language model forward pass.

    Shapes:
    * ``logits``: ``[B, T, V]``.
    * ``auxiliary_losses``: one scalar per MoE layer; empty for Dense.
    * ``routing_traces``: one entry per layer, ``None`` for a Dense layer.
    """

    logits: Tensor
    auxiliary_losses: tuple[Tensor, ...]
    routing_traces: tuple[RoutingTrace | None, ...]


class FeedForwardTransform(Protocol):
    """Interface implemented by Dense and MoE FFN modules."""

    def forward(
        self,
        hidden_states: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> FFNOutput:
        """Transform ``[..., D]`` hidden states and return an FFN delta."""
        ...


class FeedForwardFactory(Protocol):
    """Callable injected into the backbone to build each layer's FFN."""

    def __call__(self, spec: FeedForwardSpec, d_model: int) -> nn.Module:
        """Return a module implementing ``FeedForwardTransform``."""
        ...


class LanguageModel(Protocol):
    """Minimal model interface required by analysis code."""

    def forward(
        self,
        input_ids: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> BackboneOutput:
        """Return next-token logits and optional routing diagnostics."""
        ...
