import math
import sys

import pytest
import torch
from torch import nn
from torch.nn import functional

from fractal_v2.fractal_lm.sequential_pile_loader import TokenBatch
from fractal_v2.fractal_lm.validation import validate_causal_next_tokens


class FixedLogitModel(nn.Module):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = nn.Parameter(logits)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return torch.broadcast_to(
            self.logits,
            (*token_ids.shape, self.logits.shape[-1]),
        )


def test_validation_returns_exact_mean_loss_perplexity_and_input_token_count() -> None:
    # Given: fixed causal logits, shifted labels, and a model in training mode
    logits = torch.tensor(
        (
            ((2.0, 0.0), (0.0, 2.0)),
            ((0.0, 2.0), (2.0, 0.0)),
        )
    )
    labels = torch.tensor(((0, 1), (1, 0)))
    batch = TokenBatch(
        input_ids=torch.tensor(((4, 5), (6, 7))),
        labels=labels,
        input_token_count=4,
    )
    model = FixedLogitModel(logits)
    model.train()
    original_logits = model.logits.detach().clone()
    expected_loss = functional.cross_entropy(
        logits.flatten(0, -2), labels.flatten()
    ).item()

    # When: finite causal batches are validated
    result = validate_causal_next_tokens(model, (batch,))

    # Then: all label positions determine the mean without changing training state
    assert result.loss == pytest.approx(expected_loss)
    assert result.perplexity == pytest.approx(math.exp(expected_loss))
    assert result.input_token_count == 4
    assert model.training
    assert torch.equal(model.logits, original_logits)


def test_validation_accepts_a_finite_batch_callback_and_keeps_zero_input_tokens() -> (
    None
):
    # Given: an evaluation-mode model and a callback supplying a zero-count batch
    model = FixedLogitModel(torch.tensor((((1.0, 0.0),),)))
    model.eval()
    batch = TokenBatch(
        input_ids=torch.tensor(((3,),)),
        labels=torch.tensor(((0,),)),
        input_token_count=0,
    )
    callback_count = 0

    def batches() -> tuple[TokenBatch, ...]:
        nonlocal callback_count
        callback_count += 1
        return (batch,)

    # When: validation consumes the explicit finite callback result
    result = validate_causal_next_tokens(model, batches)

    # Then: validation accounting stays distinct from its label positions and state
    assert callback_count == 1
    assert result.input_token_count == 0
    assert not model.training


def test_validation_caps_perplexity_at_the_largest_finite_float() -> None:
    # Given: a finite cross-entropy whose exponential would overflow a Python float
    model = FixedLogitModel(torch.tensor((((0.0, -1_000.0),),)))
    batch = TokenBatch(
        input_ids=torch.tensor(((2,),)),
        labels=torch.tensor(((1,),)),
        input_token_count=1,
    )

    # When: the batch is validated
    result = validate_causal_next_tokens(model, (batch,))

    # Then: perplexity remains finite at the documented saturation value
    assert result.perplexity == sys.float_info.max
    assert math.isfinite(result.perplexity)
