"""Language-model validation metric interface."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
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
    # TODO(C-LM-METRICS): run inference without gradients, sum token loss and
    # count valid target tokens before computing NLL and perplexity.
    raise NotImplementedError("TODO(C-LM-METRICS): implement evaluate_language_model")
