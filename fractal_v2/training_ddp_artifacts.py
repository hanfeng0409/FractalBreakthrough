from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch.optim import AdamW

from fractal_v2.fractal_lm.checkpointing import (
    CheckpointConfiguration,
    CheckpointRequest,
    TrainingCheckpointState,
    save_after_optimizer_step,
)
from fractal_v2.fractal_lm.model_k16_l4 import IFSParamOrbitNet
from fractal_v2.fractal_lm.rank_strided_pile_loader import RankStridedPileLoader
from fractal_v2.fractal_lm.sequential_pile_loader import TokenBatch
from fractal_v2.fractal_lm.validation import (
    ValidationResult,
    validate_causal_next_tokens,
)
from fractal_v2.training_artifacts import checkpoint_metadata
from fractal_v2.training_helpers import (
    OptimizerUpdateLearningRateSchedule,
    TrainingRuntimeError,
    curve_row,
    require_finite,
)
from fractal_v2.training_runtime import (
    TrainingRequest,
    _print_status,
    _warm_start_provenance,
)
from fractal_v2.training_warm_start import ModelOnlyWarmStart


class CurveWriter(Protocol):
    def writerow(self, row: Sequence[int | float | str]) -> int: ...


@dataclass(frozen=True, slots=True)
class RankZeroUpdate:
    request: TrainingRequest
    checkpoint_configuration: CheckpointConfiguration
    model: IFSParamOrbitNet
    optimizer: AdamW
    scheduler: OptimizerUpdateLearningRateSchedule | None
    train_loader: RankStridedPileLoader
    warm_start: ModelOnlyWarmStart | None
    step: int
    tokens_seen: int
    learning_rate: float
    train_loss: float
    validation: ValidationResult | None
    validation_step: int
    validation_targets: tuple[int, ...]
    checkpoint_targets: tuple[int, ...]
    next_threshold_index: int
    accumulation_steps: int
    started_at: float


@dataclass(frozen=True, slots=True)
class RankZeroFinalValidation:
    step: int
    tokens_seen: int
    learning_rate: float
    train_loss: float
    validation: ValidationResult
    accumulation_steps: int
    started_at: float


@dataclass(frozen=True, slots=True)
class RankZeroValidationRequest:
    model: IFSParamOrbitNet
    validation_batches: Callable[[], tuple[TokenBatch, ...]] | None
    validation_targets: tuple[int, ...]
    checkpoint_targets: tuple[int, ...]
    step: int
    accumulation_steps: int
    tokens_seen: int
    learning_rate: float
    train_loss: float
    started_at: float


def validate_rank_zero(
    model: IFSParamOrbitNet,
    validation_batches: Callable[[], tuple[TokenBatch, ...]] | None,
) -> ValidationResult:
    if validation_batches is None:
        raise TrainingRuntimeError("rank zero validation batches are unavailable")
    validation = validate_causal_next_tokens(model, validation_batches)
    require_finite(validation.loss, "validation loss")
    require_finite(validation.perplexity, "validation perplexity")
    return validation


def validate_rank_zero_for_update(
    request: RankZeroValidationRequest,
) -> tuple[ValidationResult | None, int]:
    if request.validation_targets:
        validation = validate_rank_zero(request.model, request.validation_batches)
        for validation_target in request.validation_targets:
            _print_status(
                "validation",
                request.step,
                request.accumulation_steps,
                request.tokens_seen,
                request.learning_rate,
                request.train_loss,
                request.started_at,
                validation,
                validation_target,
            )
        return validation, request.step
    if request.checkpoint_targets:
        validation = validate_rank_zero(request.model, request.validation_batches)
        _print_status(
            "checkpoint_validation",
            request.step,
            request.accumulation_steps,
            request.tokens_seen,
            request.learning_rate,
            request.train_loss,
            request.started_at,
            validation,
            request.checkpoint_targets[-1],
        )
        return validation, request.step
    return None, 0


def write_rank_zero_update(writer: CurveWriter, update: RankZeroUpdate) -> None:
    event = "validation" if update.validation_targets else "optimizer_update"
    if update.checkpoint_targets and not update.validation_targets:
        event = "checkpoint_validation"
    writer.writerow(
        curve_row(
            update.step,
            update.tokens_seen,
            update.learning_rate,
            update.train_loss,
            update.validation if update.validation_step == update.step else None,
            event,
            update.validation_targets,
            update.checkpoint_targets,
        )
    )
    if update.checkpoint_targets:
        _write_checkpoints(update)
    if update.step % update.request.config.optimization.progress_interval_steps == 0:
        _print_status(
            "optimizer_progress",
            update.step,
            update.accumulation_steps,
            update.tokens_seen,
            update.learning_rate,
            update.train_loss,
            update.started_at,
            None,
        )


def write_final_validation(
    writer: CurveWriter, final_validation: RankZeroFinalValidation
) -> None:
    writer.writerow(
        curve_row(
            final_validation.step,
            final_validation.tokens_seen,
            final_validation.learning_rate,
            final_validation.train_loss,
            final_validation.validation,
            "final_validation",
            (),
            (),
        )
    )
    _print_status(
        "final_validation",
        final_validation.step,
        final_validation.accumulation_steps,
        final_validation.tokens_seen,
        final_validation.learning_rate,
        final_validation.train_loss,
        final_validation.started_at,
        final_validation.validation,
    )


def _write_checkpoints(update: RankZeroUpdate) -> None:
    if update.validation is None:
        raise TrainingRuntimeError("checkpoint requires validation metadata")
    checkpoint_result = save_after_optimizer_step(
        CheckpointRequest(
            configuration=update.checkpoint_configuration,
            metadata=checkpoint_metadata(
                update.request.config,
                update.request.config_path,
                update.validation,
                _warm_start_provenance(update.warm_start),
            ),
            state=TrainingCheckpointState(
                model=update.model,
                optimizer=update.optimizer,
                scheduler=update.scheduler,
                step=update.step,
                tokens_seen=update.tokens_seen,
                next_threshold_index=update.next_threshold_index,
                loader_state=update.train_loader.state,
                rng_state=torch.get_rng_state(),
            ),
            optimizer_step_succeeded=True,
        )
    )
    for checkpoint in checkpoint_result.model_only_checkpoints:
        _print_status(
            "checkpoint",
            update.step,
            update.accumulation_steps,
            update.tokens_seen,
            update.learning_rate,
            update.train_loss,
            update.started_at,
            update.validation,
            None,
            checkpoint.target_tokens,
            checkpoint.actual_tokens,
            checkpoint.path,
        )
    if checkpoint_result.full_resume_checkpoint is not None:
        checkpoint = checkpoint_result.full_resume_checkpoint
        _print_status(
            "checkpoint_resume",
            update.step,
            update.accumulation_steps,
            update.tokens_seen,
            update.learning_rate,
            update.train_loss,
            update.started_at,
            update.validation,
            None,
            checkpoint.target_tokens,
            checkpoint.actual_tokens,
            checkpoint.path,
        )
