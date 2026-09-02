from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional
from fractal_v2.training_helpers import build_optimizer
from fractal_v2.training_full_resume import (
    FullResumeCheckpoint,
    apply_full_resume_checkpoint,
    load_full_resume_checkpoint,
)

from fractal_v2.fractal_lm.checkpointing import (
    CheckpointConfiguration,
    CheckpointRequest,
    TokenThresholdSchedule,
    TrainingCheckpointState,
    save_after_optimizer_step,
)
from fractal_v2.transformer_pp import build_model
from fractal_v2.fractal_lm.sequential_pile_loader import SequentialPileLoader
from fractal_v2.fractal_lm.validation import (
    ValidationResult,
    validate_causal_next_tokens,
)
from fractal_v2.memory_trace import parameter_dtype_trace
from fractal_v2.training_artifacts import (
    ManifestRequest,
    TrainingSummary,
    checkpoint_metadata,
    write_manifest,
)
from fractal_v2.training_config import (
    OptimizationConfig,
    TrainingConfig,
    require_long_training_confirmation,
    resolve_dataset_paths,
)
from fractal_v2.training_distributed import DistributedTrainingContext
from fractal_v2.training_helpers import (
    TrainingRuntimeError,
    autocast_context,
    build_scheduler,
    curve_row,
    device_from_name,
    move_batch,
    require_finite,
    validation_callback,
)
from fractal_v2.training_preflight import preflight_data_capacity
from fractal_v2.training_warm_start import (
    ModelOnlyWarmStart,
    WarmStartProvenance,
    apply_model_only_warm_start,
    load_model_only_warm_start,
)


@dataclass(frozen=True, slots=True)
class RunDirectoryAlreadyExistsError(FileExistsError):
    path: Path

    def __str__(self) -> str:
        return f"refusing to overwrite training run directory: {self.path}"


@dataclass(frozen=True, slots=True)
class TrainingRequest:
    config: TrainingConfig
    config_path: Path
    run_directory: Path
    data_root: Path | None
    allow_long_training: bool
    warm_start_model_path: Path | None = None
    resume_checkpoint_path: Path | None = None


@dataclass(frozen=True, slots=True)
class TokenValidationSchedule:
    interval_tokens: int

    def __post_init__(self) -> None:
        if self.interval_tokens <= 0:
            raise TrainingRuntimeError("validation token interval must be positive")

    def crossed_targets(
        self, *, tokens_seen: int, next_target_tokens: int
    ) -> tuple[int, ...]:
        targets: list[int] = []
        target = next_target_tokens
        while target <= tokens_seen:
            targets.append(target)
            target += self.interval_tokens
        return tuple(targets)


def run_training(request: TrainingRequest) -> TrainingSummary:
    """Train through the original local path or a torchrun DDP process group."""
    if request.warm_start_model_path is not None and request.resume_checkpoint_path is not None:
        raise TrainingRuntimeError(
            "--warm-start-model and --resume-checkpoint are mutually exclusive"
        )
    context = DistributedTrainingContext.from_environment(
        request.config.optimization.device
    )
    if not context.is_distributed:
        return _run_single_training(request)
    try:
        from fractal_v2.training_ddp_runtime import run_distributed_training

        return run_distributed_training(request, context)
    finally:
        context.close()


def _run_single_training(request: TrainingRequest) -> TrainingSummary:
    """Train bounded causal-LM steps and persist curve, manifest, and threshold checkpoints."""
    require_long_training_confirmation(request.config, request.allow_long_training)
    run_directory = request.run_directory.resolve()
    if run_directory.exists():
        raise RunDirectoryAlreadyExistsError(run_directory)
    tokens_per_batch = (
        request.config.optimization.batch_size * request.config.model.context_length
    )
    accumulation_steps = request.config.optimization.gradient_accumulation_steps
    tokens_per_optimizer_step = tokens_per_batch * accumulation_steps
    if request.config.optimization.max_input_tokens < tokens_per_optimizer_step:
        raise TrainingRuntimeError(
            "max_input_tokens must cover one complete gradient accumulation window"
        )
    if request.config.optimization.max_input_tokens % tokens_per_optimizer_step != 0:
        raise TrainingRuntimeError(
            "max_input_tokens must cover complete gradient accumulation windows"
        )
    paths = resolve_dataset_paths(
        request.config, request.config_path, request.data_root
    )
    preflight = preflight_data_capacity(paths, request.config)
    warm_start = _load_warm_start(request.warm_start_model_path)
    resume_checkpoint = _load_full_resume(request)
    device = device_from_name(request.config.optimization.device)
    run_directory.mkdir(parents=True)
    torch.manual_seed(request.config.optimization.seed)
    train_loader = SequentialPileLoader(
        preflight.train_reader,
        batch_size=request.config.optimization.batch_size,
        context_length=request.config.model.context_length,
        state=(resume_checkpoint.loader_state if resume_checkpoint is not None else None),
    )
    validation_batches = validation_callback(
        preflight.validation_reader, request.config, device
    )
    parameter_dtype = (
        torch.bfloat16
        if request.config.optimization.parameter_dtype == "bfloat16"
        else torch.float32
    )
    model = build_model(request.config.model).to(
        device=device, dtype=parameter_dtype
    )
    if warm_start is not None:
        apply_model_only_warm_start(model, warm_start)
        print(
            f"event=warm_start source_checkpoint={warm_start.provenance['source_checkpoint_path']}",
            flush=True,
        )
    parameter_dtype_trace(model)
    training_model = _training_model_for_optimization(
        model, request.config.optimization
    )
    optimizer = build_optimizer(model, request.config)
    scheduler = build_scheduler(request.config, optimizer, tokens_per_batch)
    if resume_checkpoint is not None:
        apply_full_resume_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            checkpoint=resume_checkpoint,
        )
        print(
            f"event=resume_checkpoint source_checkpoint={resume_checkpoint.path}",
            flush=True,
        )
    checkpoint_configuration = CheckpointConfiguration(
        directory=run_directory / "checkpoints",
        schedule=TokenThresholdSchedule(request.config.checkpoints.thresholds),
        save_full_resume=request.config.checkpoints.save_full_resume,
    )
    validation_schedule = TokenValidationSchedule(
        request.config.optimization.validation_interval_tokens
    )
    step = resume_checkpoint.step if resume_checkpoint is not None else 0
    tokens_seen = resume_checkpoint.tokens_seen if resume_checkpoint is not None else 0
    next_threshold_index = (
        resume_checkpoint.next_threshold_index if resume_checkpoint is not None else 0
    )
    next_validation_target = _next_validation_target_after(
        tokens_seen=tokens_seen,
        interval_tokens=validation_schedule.interval_tokens,
    )
    train_loss = math.nan
    validation: ValidationResult | None = None
    validation_step = 0
    learning_rate = request.config.optimization.learning_rate
    started_at = time.monotonic()
    with (run_directory / "curve.csv").open("x", newline="") as curve_file:
        writer = csv.writer(curve_file)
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
            tokens_seen + tokens_per_optimizer_step
            <= request.config.optimization.max_input_tokens
        ):
            learning_rate = (
                scheduler.set_for_update(step + 1)
                if scheduler is not None
                else request.config.optimization.learning_rate
            )
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss_sum = 0.0
            accumulated_loss_tokens = 0
            for _ in range(accumulation_steps):
                batch = move_batch(train_loader.next_batch(), device)
                with autocast_context(request.config, device):
                    logits = training_model(batch.input_ids)
                    loss = functional.cross_entropy(
                        logits.float().flatten(0, -2), batch.labels.flatten()
                    )
                micro_loss = loss.item()
                require_finite(micro_loss, "train loss")
                accumulated_loss_sum += micro_loss * batch.input_token_count
                accumulated_loss_tokens += batch.input_token_count
                (loss / accumulation_steps).backward()
                del batch, logits, loss
            train_loss = accumulated_loss_sum / accumulated_loss_tokens
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), request.config.optimization.max_grad_norm
            )
            optimizer.step()
            step += 1
            tokens_seen += accumulated_loss_tokens
            validation_targets = validation_schedule.crossed_targets(
                tokens_seen=tokens_seen,
                next_target_tokens=next_validation_target,
            )
            if validation_targets:
                next_validation_target = (
                    validation_targets[-1] + validation_schedule.interval_tokens
                )
                for validation_target in validation_targets:
                    validation = validate_causal_next_tokens(model, validation_batches)
                    require_finite(validation.loss, "validation loss")
                    require_finite(validation.perplexity, "validation perplexity")
                    _print_status(
                        "validation",
                        step,
                        accumulation_steps,
                        tokens_seen,
                        learning_rate,
                        train_loss,
                        started_at,
                        validation,
                        validation_target,
                    )
                validation_step = step
            checkpoint_targets = checkpoint_configuration.schedule.crossed_thresholds(
                tokens_seen=tokens_seen,
                next_threshold_index=next_threshold_index,
            )
            if checkpoint_targets and not validation_targets:
                validation = validate_causal_next_tokens(model, validation_batches)
                require_finite(validation.loss, "validation loss")
                require_finite(validation.perplexity, "validation perplexity")
                validation_step = step
                _print_status(
                    "checkpoint_validation",
                    step,
                    accumulation_steps,
                    tokens_seen,
                    learning_rate,
                    train_loss,
                    started_at,
                    validation,
                    checkpoint_targets[-1],
                )
            event = "validation" if validation_targets else "optimizer_update"
            if checkpoint_targets and not validation_targets:
                event = "checkpoint_validation"
            writer.writerow(
                curve_row(
                    step,
                    tokens_seen,
                    learning_rate,
                    train_loss,
                    validation if validation_step == step else None,
                    event,
                    validation_targets,
                    checkpoint_targets,
                )
            )
            curve_file.flush()
            if checkpoint_targets:
                if validation is None:
                    raise TrainingRuntimeError(
                        "checkpoint requires validation metadata"
                    )
                checkpoint_result = save_after_optimizer_step(
                    CheckpointRequest(
                        configuration=checkpoint_configuration,
                        metadata=checkpoint_metadata(
                            request.config,
                            request.config_path,
                            validation,
                            _warm_start_provenance(warm_start),
                        ),
                        state=TrainingCheckpointState(
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=step,
                            tokens_seen=tokens_seen,
                            next_threshold_index=next_threshold_index,
                            loader_state=train_loader.state,
                            rng_state=torch.get_rng_state(),
                        ),
                        optimizer_step_succeeded=True,
                    )
                )
                next_threshold_index = checkpoint_result.next_threshold_index
                for checkpoint in checkpoint_result.model_only_checkpoints:
                    _print_status(
                        "checkpoint",
                        step,
                        accumulation_steps,
                        tokens_seen,
                        learning_rate,
                        train_loss,
                        started_at,
                        validation,
                        None,
                        checkpoint.target_tokens,
                        checkpoint.actual_tokens,
                        checkpoint.path,
                    )
                if checkpoint_result.full_resume_checkpoint is not None:
                    checkpoint = checkpoint_result.full_resume_checkpoint
                    _print_status(
                        "checkpoint_resume",
                        step,
                        accumulation_steps,
                        tokens_seen,
                        learning_rate,
                        train_loss,
                        started_at,
                        validation,
                        None,
                        checkpoint.target_tokens,
                        checkpoint.actual_tokens,
                        checkpoint.path,
                    )
            if step % request.config.optimization.progress_interval_steps == 0:
                _print_status(
                    "optimizer_progress",
                    step,
                    accumulation_steps,
                    tokens_seen,
                    learning_rate,
                    train_loss,
                    started_at,
                    None,
                )
        if validation is None or validation_step != step:
            validation = validate_causal_next_tokens(model, validation_batches)
            require_finite(validation.loss, "validation loss")
            require_finite(validation.perplexity, "validation perplexity")
            writer.writerow(
                curve_row(
                    step,
                    tokens_seen,
                    learning_rate,
                    train_loss,
                    validation,
                    "final_validation",
                    (),
                    (),
                )
            )
            curve_file.flush()
            _print_status(
                "final_validation",
                step,
                accumulation_steps,
                tokens_seen,
                learning_rate,
                train_loss,
                started_at,
                validation,
            )
    if validation is None:
        raise TrainingRuntimeError("training produced no validation result")
    summary = TrainingSummary(
        step=step,
        tokens_seen=tokens_seen,
        train_loss=train_loss,
        validation_loss=validation.loss,
        validation_perplexity=validation.perplexity,
    )
    write_manifest(
        ManifestRequest(
            run_directory=run_directory,
            config=request.config,
            config_path=request.config_path,
            summary=summary,
            warm_start=_warm_start_provenance(warm_start),
        )
    )
    _print_status(
        "final_state",
        step,
        accumulation_steps,
        tokens_seen,
        learning_rate,
        train_loss,
        started_at,
        validation,
    )
    return summary


def _load_warm_start(path: Path | None) -> ModelOnlyWarmStart | None:
    return load_model_only_warm_start(path) if path is not None else None


def _load_full_resume(request: TrainingRequest) -> FullResumeCheckpoint | None:
    if request.resume_checkpoint_path is None:
        return None
    return load_full_resume_checkpoint(
        request.resume_checkpoint_path,
        expected_config=request.config,
        config_path=request.config_path,
    )


def _next_validation_target_after(*, tokens_seen: int, interval_tokens: int) -> int:
    return ((tokens_seen // interval_tokens) + 1) * interval_tokens


def _training_model_for_optimization(
    model: torch.nn.Module, optimization: OptimizationConfig
) -> torch.nn.Module:
    if optimization.compile_model:
        return torch.compile(model)
    match optimization.regional_compile:
        case "none":
            return model
        case "nested_block":
            _enable_nested_compile_regions()
            model.use_nested_compile_regions = True
            return torch.compile(model)


def _enable_nested_compile_regions() -> None:
    if not hasattr(torch.compiler, "nested_compile_region"):
        raise TrainingRuntimeError(
            "regional_compile=nested_block requires torch.compiler.nested_compile_region"
        )
    if hasattr(torch._dynamo.config, "enable_invoke_subgraph_regional_compile"):
        torch._dynamo.config.enable_invoke_subgraph_regional_compile = True


def _warm_start_provenance(
    warm_start: ModelOnlyWarmStart | None,
) -> WarmStartProvenance | None:
    return warm_start.provenance if warm_start is not None else None


def _print_status(
    event: str,
    step: int,
    accumulation_steps: int,
    tokens_seen: int,
    learning_rate: float,
    train_loss: float,
    started_at: float,
    validation: ValidationResult | None,
    validation_target: int | None = None,
    checkpoint_target: int | None = None,
    checkpoint_actual_tokens: int | None = None,
    checkpoint_path: Path | None = None,
) -> None:
    elapsed_seconds = max(time.monotonic() - started_at, 1e-9)
    fields = [
        f"event={event}",
        f"step={step}",
        f"microsteps={step * accumulation_steps}",
        f"tokens_seen={tokens_seen}",
        f"learning_rate={learning_rate:.12g}",
        f"train_loss={train_loss:.6f}",
        f"elapsed_seconds={elapsed_seconds:.3f}",
        f"throughput_tokens_per_second={tokens_seen / elapsed_seconds:.3f}",
    ]
    if validation is not None:
        fields.extend(
            (
                f"validation_loss={validation.loss:.6f}",
                f"validation_perplexity={validation.perplexity:.6f}",
            )
        )
    if validation_target is not None:
        fields.append(f"validation_target={validation_target}")
    if checkpoint_target is not None:
        fields.append(f"checkpoint_target={checkpoint_target}")
    if checkpoint_actual_tokens is not None:
        fields.append(f"checkpoint_actual_tokens={checkpoint_actual_tokens}")
    if checkpoint_path is not None:
        fields.append(f"checkpoint_path={checkpoint_path}")
    print(" ".join(fields), flush=True)
