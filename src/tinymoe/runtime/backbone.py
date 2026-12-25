"""Decoder-only Transformer with an injected FFN per layer."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tinymoe.contracts import (
    BackboneOutput,
    FeedForwardFactory,
    ModelSpec,
    RoutingIntervention,
    RoutingTrace,
)


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * self.weight


class CausalAttention(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        d, h = spec.d_model, spec.head_dim
        if h % 2 or d != spec.num_attention_heads * h:
            raise ValueError("RoPE requires an even head_dim and d_model = heads * head_dim")
        self.heads = spec.num_attention_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        freq = 10000 ** (-torch.arange(0, h, 2, dtype=torch.float32) / h)
        phase = torch.outer(torch.arange(spec.context_length, dtype=torch.float32), freq)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def rotate(self, x: Tensor) -> Tensor:
        t = x.size(-2)
        cos, sin = self.cos[:t].float(), self.sin[:t].float()
        even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2).to(x.dtype)

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, -1).transpose(1, 3).unbind(2)
        y = F.scaled_dot_product_attention(self.rotate(q), self.rotate(k), v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(b, t, d))


class TransformerBlock(nn.Module):
    def __init__(self, spec: ModelSpec, layer_index: int, build_feed_forward: FeedForwardFactory):
        super().__init__()
        self.layer_index = layer_index
        self.attention_norm = RMSNorm(spec.d_model)
        self.attention = CausalAttention(spec)
        self.ffn_norm = RMSNorm(spec.d_model)
        self.ffn = build_feed_forward(spec.feed_forward, spec.d_model)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> tuple[Tensor, Tensor | None, RoutingTrace | None]:
        x = hidden_states + self.attention(self.attention_norm(hidden_states))
        result = self.ffn(self.ffn_norm(x), routing_intervention=routing_intervention)
        return x + result.hidden_states, result.auxiliary_loss, result.routing


class TransformerBackbone(nn.Module):
    def __init__(self, spec: ModelSpec, build_feed_forward: FeedForwardFactory):
        super().__init__()
        if spec.dropout != 0:
            raise ValueError("This backbone requires zero dropout")
        self.spec = spec
        self.embedding = nn.Embedding(spec.vocab_size, spec.d_model)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(
            TransformerBlock(spec, i, build_feed_forward) for i in range(spec.num_layers)
        )
        self.norm = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def forward(
        self,
        input_ids: Tensor,
        *,
        routing_intervention: RoutingIntervention | None = None,
    ) -> BackboneOutput:
        if input_ids.ndim != 2 or not 0 < input_ids.size(1) <= self.spec.context_length:
            raise ValueError("Expected [batch, time] within context_length")
        x = self.embedding(input_ids)
        losses, traces = [], []
        for block in self.blocks:
            x, loss, trace = block(x, routing_intervention=routing_intervention)
            if loss is not None:
                losses.append(loss)
            traces.append(trace)
        return BackboneOutput(self.lm_head(self.norm(x)), tuple(losses), tuple(traces))
