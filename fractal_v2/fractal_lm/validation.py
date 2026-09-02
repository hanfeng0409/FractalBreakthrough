from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Final, Protocol, TypeAlias

import torch
from torch.nn import functional

from fractal_v2.fractal_lm.sequential_pile_loader import TokenBatch

_MAX_LOG_PERPLEXITY: Final = math.log(sys.float_info.max)

ValidationBatches: TypeAlias = Iterable[TokenBatch] | Callable[[], Iterable[TokenBatch]]


class CausalLanguageModel(Protocol):
    training: bool

    def __call__(self, token_ids: torch.Tensor, /) -> torch.Tensor: ...

    def eval(self) -> CausalLanguageModel: ...

    def train(self, mode: bool = True, /) -> CausalLanguageModel: ...


@dataclass(frozen=True, slots=True)
class ValidationResult:
    loss: float
    perplexity: float
    input_token_count: int


def validate_causal_next_tokens(
    model: CausalLanguageModel,
    batches: ValidationBatches,
) -> ValidationResult:
    """Validate next-token predictions without changing model weights or train mode.

    Perplexity saturates at the largest finite Python float when its exponential
    would otherwise overflow.
    """
    batch_iterable = batches() if callable(batches) else batches
    was_training = model.training
    model.eval()
    total_loss = 0.0
    label_count = 0
    input_token_count = 0
    try:
        with torch.inference_mode():
            for batch in batch_iterable:
                logits = model(batch.input_ids)
                total_loss += functional.cross_entropy(
                    logits.float().flatten(0, -2),
                    batch.labels.flatten(),
                    reduction="sum",
                ).item()
                label_count += batch.labels.numel()
                input_token_count += batch.input_token_count
    finally:
        model.train(was_training)

    loss = total_loss / label_count
    perplexity = sys.float_info.max if loss >= _MAX_LOG_PERPLEXITY else math.exp(loss)
    return ValidationResult(
        loss=loss,
        perplexity=perplexity,
        input_token_count=input_token_count,
    )
