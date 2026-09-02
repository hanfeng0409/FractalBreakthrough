from __future__ import annotations

import csv
import math
import time
from contextlib import nullcontext

import torch
from torch.nn import functional

from fractal_v2.fractal_lm.validation import ValidationResult
from fractal_v2.training_artifacts import (
    ManifestRequest,
    TrainingSummary,
    write_manifest,
)
from fractal_v2.training_ddp_artifacts import (
    CurveWriter,
    RankZeroFinalValidation,
    RankZeroUpdate,
    RankZeroValidationRequest,
    validate_rank_zero,
    validate_rank_zero_for_update,
    write_final_validation,
    write_rank_zero_update,
)
from fractal_v2.training_ddp_setup import (
    DdpTrainingSetup,
    prepare_distributed_training,
)
from fractal_v2.training_distributed import DistributedTrainingContext
from fractal_v2.training_helpers import (
    OptimizerUpdateLearningRateSchedule,
    TrainingRuntimeError,
    autocast_context,
    move_batch,
    require_finite,
)
from fractal_v2.training_runtime import (
    TrainingRequest,
    _next_validation_target_after,
    _print_status,
    _warm_start_provenance,
)


def run_distributed_training(
    request: TrainingRequest, context: DistributedTrainingContext
) -> TrainingSummary:
    """Run a rank-strided DDP training slice with rank-zero artifacts."""
    setup = prepare_distributed_training(request, context)
    step = setup.initial_step
    tokens_seen = setup.initial_tokens_seen
    next_threshold_index = setup.initial_next_threshold_index
    next_validation_target = _next_validation_target_after(
        tokens_seen=tokens_seen,
        interval_tokens=setup.validation_schedule.interval_tokens,
    )
    train_loss = math.nan
    validation: ValidationResult | None = None
    validation_step = 0
    learning_rate = request.config.optimization.learning_rate
    started_at = time.monotonic()
    curve_context = (
        (setup.run_directory / "curve.csv").open("x", newline="")
        if context.is_rank_zero
        else nullcontext()
    )
    with curve_context as curve_file:
        writer: CurveWriter | None = (
            csv.writer(curve_file) if curve_file is not None else None
        )
        if writer is not None:
            writer.writerow(
                (
                    "step",
                    "tokens_seen",
                    "learning_rate",
                    "train_loss",
                    "validation_loss",
                    "validation_perplexity",
                    "event",
                    "validation_targets",
                    "checkpoint_targets",
                )
            )
        while (
            tokens_seen + setup.accounting.tokens_per_optimizer_step
            <= request.config.optimization.max_input_tokens
        ):
            learning_rate = _learning_rate_for_step(request, setup.scheduler, step)
            optimizer = setup.optimizer
            optimizer.zero_grad(set_to_none=True)
            loss_numerator, local_token_count = _backward_accumulated_microsteps(
                request,
                setup,
            )
            global_loss_numerator, global_token_count = context.aggregate_train_metrics(
                loss_numerator=loss_numerator,
                token_count=local_token_count,
                device=setup.device,
            )
            train_loss = global_loss_numerator / global_token_count
            torch.nn.utils.clip_grad_norm_(
                setup.model.parameters(), request.config.optimization.max_grad_norm
            )
            optimizer.step()
            step += 1
            tokens_seen += global_token_count
            validation_targets = setup.validation_schedule.crossed_targets(
                tokens_seen=tokens_seen,
                next_target_tokens=next_validation_target,
            )
            if validation_targets:
                next_validation_target = (
                    validation_targets[-1] + setup.validation_schedule.interval_tokens
                )
            checkpoint_targets = (
                setup.checkpoint_configuration.schedule.crossed_thresholds(
                    tokens_seen=tokens_seen,
                    next_threshold_index=next_threshold_index,
                )
            )
            context.barrier()
            if context.is_rank_zero:
                validation, validation_step = validate_rank_zero_for_update(
                    RankZeroValidationRequest(
                        model=setup.model,
                        validation_batches=setup.validation_batches,
                        validation_targets=validation_targets,
                        checkpoint_targets=checkpoint_targets,
                        step=step,
                        accumulation_steps=setup.accounting.accumulation_steps,
                        tokens_seen=tokens_seen,
                        learning_rate=learning_rate,
                        train_loss=train_loss,
                        started_at=started_at,
                    )
                )
                if writer is None or curve_file is None:
                    raise TrainingRuntimeError("rank zero curve writer is unavailable")
                write_rank_zero_update(
                    writer,
                    RankZeroUpdate(
                        request=request,
                        checkpoint_configuration=setup.checkpoint_configuration,
                        model=setup.model,
                        optimizer=optimizer,
                        scheduler=setup.scheduler,
                        train_loader=setup.train_loader,
                        warm_start=setup.warm_start,
                        step=step,
                        tokens_seen=tokens_seen,
                        learning_rate=learning_rate,
                        train_loss=train_loss,
                        validation=validation,
                        validation_step=validation_step,
                        validation_targets=validation_targets,
                        checkpoint_targets=checkpoint_targets,
                        next_threshold_index=next_threshold_index,
                        accumulation_steps=setup.accounting.accumulation_steps,
                        started_at=started_at,
                    ),
                )
                curve_file.flush()
            next_threshold_index += len(checkpoint_targets)
            context.barrier()
        if context.is_rank_zero and (validation is None or validation_step != step):
            validation = validate_rank_zero(setup.model, setup.validation_batches)
            if writer is None or curve_file is None:
                raise TrainingRuntimeError("rank zero curve writer is unavailable")
            write_final_validation(
                writer,
                RankZeroFinalValidation(
                    step=step,
                    tokens_seen=tokens_seen,
                    learning_rate=learning_rate,
                    train_loss=train_loss,
                    validation=validation,
                    accumulation_steps=setup.accounting.accumulation_steps,
                    started_at=started_at,
                ),
            )
            curve_file.flush()
        context.barrier()
        final_validation = context.broadcast_validation(validation, setup.device)
    summary = TrainingSummary(
        step=step,
        tokens_seen=tokens_seen,
        train_loss=train_loss,
        validation_loss=final_validation.loss,
        validation_perplexity=final_validation.perplexity,
    )
    if context.is_rank_zero:
        write_manifest(
            ManifestRequest(
                run_directory=setup.run_directory,
                config=request.config,
                config_path=request.config_path,
                summary=summary,
                warm_start=_warm_start_provenance(setup.warm_start),
            )
        )
        _print_status(
            "final_state",
            step,
            setup.accounting.accumulation_steps,
            tokens_seen,
            learning_rate,
            train_loss,
            started_at,
            final_validation,
        )
    context.barrier()
    return summary


def _learning_rate_for_step(
    request: TrainingRequest,
    scheduler: OptimizerUpdateLearningRateSchedule | None,
    step: int,
) -> float:
    if scheduler is None:
        return request.config.optimization.learning_rate
    return scheduler.set_for_update(step + 1)


def _backward_accumulated_microsteps(
    request: TrainingRequest,
    setup: DdpTrainingSetup,
) -> tuple[float, int]:
    loss_numerator = 0.0
    local_token_count = 0
    for microstep in range(setup.accounting.accumulation_steps):
        with setup.training_model.gradient_sync_context(
            is_final_microstep=microstep == setup.accounting.accumulation_steps - 1
        ):
            batch = move_batch(setup.train_loader.next_batch(), setup.device)
            with autocast_context(request.config, setup.device):
                logits = setup.training_model.module(batch.input_ids)
                loss = functional.cross_entropy(
                    logits.float().flatten(0, -2), batch.labels.flatten()
                )
            micro_loss = loss.item()
            require_finite(micro_loss, "train loss")
            loss_numerator += micro_loss * batch.input_token_count
            local_token_count += batch.input_token_count
            (loss / setup.accounting.accumulation_steps).backward()
            del batch, logits, loss
    return loss_numerator, local_token_count
