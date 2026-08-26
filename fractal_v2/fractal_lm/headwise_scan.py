from __future__ import annotations

from dataclasses import dataclass

import torch

from fractal_v2.fractal_lm.model_k16_l4_types import ScanAlgorithm
from fractal_v2.fractal_lm.scan import (
    F1Prefixes,
    F1State,
    F1Updates,
    scan_f1_prefixes,
)


@dataclass(frozen=True, slots=True)
class HeadwiseF1State:
    u: torch.Tensor
    logit_g: torch.Tensor
    tau: torch.Tensor


@dataclass(frozen=True, slots=True)
class HeadwiseF1Updates:
    address: torch.Tensor
    direction: torch.Tensor
    gamma_weight: torch.Tensor
    tau_value: torch.Tensor


@dataclass(frozen=True, slots=True)
class HeadwiseF1Prefixes:
    u: torch.Tensor
    logit_g: torch.Tensor
    tau: torch.Tensor
    final_state: HeadwiseF1State


@dataclass(frozen=True, slots=True)
class HeadwiseScanConfigurationError(ValueError):
    detail: str

    def __str__(self) -> str:
        return self.detail


def scan_f1_prefixes_headwise(
    state: HeadwiseF1State,
    updates: HeadwiseF1Updates,
    chunk_size: int,
    operator_group_size: int | None = None,
    algorithm: ScanAlgorithm = "prefix_product",
) -> HeadwiseF1Prefixes:
    """Scan independent block-diagonal d_model heads through the dense scan."""
    batch_size, operator_count, head_count, head_dimension = state.u.shape
    _, sequence_length, update_head_count, update_head_dimension = (
        updates.direction.shape
    )
    if (head_count, head_dimension) != (update_head_count, update_head_dimension):
        raise HeadwiseScanConfigurationError(
            "head state and update dimensions must match"
        )

    flat_state = F1State(
        state.u.permute(0, 2, 1, 3).reshape(
            batch_size * head_count, operator_count, head_dimension
        ),
        state.logit_g.unsqueeze(1)
        .expand(batch_size, head_count, operator_count)
        .reshape(batch_size * head_count, operator_count),
        state.tau.permute(0, 2, 1, 3).reshape(
            batch_size * head_count, operator_count, head_dimension
        ),
    )
    flat_updates = F1Updates(
        updates.address.unsqueeze(1)
        .expand(batch_size, head_count, sequence_length, operator_count)
        .reshape(batch_size * head_count, sequence_length, operator_count),
        updates.direction.permute(0, 2, 1, 3).reshape(
            batch_size * head_count, sequence_length, head_dimension
        ),
        updates.gamma_weight.unsqueeze(1)
        .expand(batch_size, head_count, sequence_length, operator_count)
        .reshape(batch_size * head_count, sequence_length, operator_count),
        updates.tau_value.permute(0, 2, 1, 3).reshape(
            batch_size * head_count, sequence_length, head_dimension
        ),
    )
    flat_prefixes: F1Prefixes = scan_f1_prefixes(
        flat_state,
        flat_updates,
        chunk_size=chunk_size,
        operator_group_size=operator_group_size,
        algorithm=algorithm,
    )
    return HeadwiseF1Prefixes(
        flat_prefixes.u.reshape(
            batch_size, head_count, sequence_length, operator_count, head_dimension
        ).permute(0, 2, 3, 1, 4),
        flat_prefixes.logit_g.reshape(
            batch_size, head_count, sequence_length, operator_count
        )[:, 0],
        flat_prefixes.tau.reshape(
            batch_size, head_count, sequence_length, operator_count, head_dimension
        ).permute(0, 2, 3, 1, 4),
        HeadwiseF1State(
            flat_prefixes.final_state.u.reshape(
                batch_size, head_count, operator_count, head_dimension
            ).permute(0, 2, 1, 3),
            flat_prefixes.final_state.logit_g.reshape(
                batch_size, head_count, operator_count
            )[:, 0],
            flat_prefixes.final_state.tau.reshape(
                batch_size, head_count, operator_count, head_dimension
            ).permute(0, 2, 1, 3),
        ),
    )
