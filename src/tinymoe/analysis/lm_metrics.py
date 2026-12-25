"""Language-model validation metric interface."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from tinymoe.contracts import LanguageModel


@dataclass(frozen=True, slots=True)
class LanguageModelMetrics:
    """Token-weighted language modeling result for one split and checkpoint."""

    split: str
    tokens: int
    nll: float
    perplexity: float


def evaluate_language_model(
    model: LanguageModel,
    batches: Iterable[tuple[Tensor, Tensor]],
    *,
    split: str,
    device: torch.device | str,
) -> LanguageModelMetrics:
    """Evaluate next-token cross entropy without auxiliary-loss contamination."""
    if isinstance(model, torch.nn.Module):
        model.eval()

    loss_sum = 0.0
    token_count = 0
    with torch.inference_mode():
        for input_ids, targets in batches:
            input_ids = input_ids.to(device=device, dtype=torch.long)
            targets = targets.to(device=device, dtype=torch.long)
            if input_ids.shape != targets.shape:
                raise ValueError("input_ids and targets must have the same shape")
            if targets.numel() == 0:
                continue

            logits = model(input_ids).logits
            if logits.ndim != 3 or logits.shape[:2] != targets.shape:
                raise ValueError(
                    "model logits must have shape [batch, sequence, vocabulary]"
                )
            vocabulary = logits.shape[-1]
            loss_sum += (
                F.cross_entropy(
                    logits.reshape(-1, vocabulary).float(),
                    targets.reshape(-1),
                    reduction="sum",
                )
                .double()
                .item()
            )
            token_count += targets.numel()

    if token_count == 0:
        raise ValueError("evaluation produced no target tokens")

    nll = loss_sum / token_count
    max_log = math.log(sys.float_info.max)
    perplexity = math.exp(nll) if nll <= max_log else math.inf
    return LanguageModelMetrics(
        split=split,
        tokens=token_count,
        nll=nll,
        perplexity=perplexity,
    )
