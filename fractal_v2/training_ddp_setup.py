from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.optim import AdamW

from fractal_v2.fractal_lm.checkpointing import (
    CheckpointConfiguration,
    TokenThresholdSchedule,
)
from fractal_v2.fractal_lm.model_k16_l4 import IFSParamOrbitNet
from fractal_v2.fractal_lm.rank_strided_pile_loader import RankStridedPileLoader
from fractal_v2.fractal_lm.sequential_pile_loader import TokenBatch
from fractal_v2.memory_trace import parameter_dtype_trace
from fractal_v2.training_config import (
    require_long_training_confirmation,
    resolve_dataset_paths,
)
from fractal_v2.training_distributed import (
    DistributedTrainingContext,
    DistributedTrainingModel,
    GlobalTokenAccounting,
)
from fractal_v2.training_helpers import (
    OptimizerUpdateLearningRateSchedule,
    build_scheduler,
    validation_callback,
)
from fractal_v2.training_preflight import preflight_data_capacity
from fractal_v2.training_runtime import (
    RunDirectoryAlreadyExistsError,
    TokenValidationSchedule,
    TrainingRequest,
    _load_warm_start,
    _training_model_for_optimization,
)
from fractal_v2.training_warm_start import (
    ModelOnlyWarmStart,
    apply_model_only_warm_start,
)


@dataclass(frozen=True, slots=True)
class DdpTrainingSetup:
    run_directory: Path
    accounting: GlobalTokenAccounting
    device: torch.device
    train_loader: RankStridedPileLoader
    validation_batches: Callable[[], tuple[TokenBatch, ...]] | None
    model: IFSParamOrbitNet
    training_model: DistributedTrainingModel
    optimizer: AdamW
    scheduler: OptimizerUpdateLearningRateSchedule | None
    checkpoint_configuration: CheckpointConfiguration
    validation_schedule: TokenValidationSchedule
    warm_start: ModelOnlyWarmStart | None


def prepare_distributed_training(
    request: TrainingRequest, context: DistributedTrainingContext
) -> DdpTrainingSetup:
    require_long_training_confirmation(request.config, request.allow_long_training)
    run_directory = request.run_directory.resolve()
    if context.is_rank_zero and run_directory.exists():
        raise RunDirectoryAlreadyExistsError(run_directory)
    local_batch_tokens = (
        request.config.optimization.batch_size * request.config.model.context_length
    )
    accounting = GlobalTokenAccounting(
        local_batch_tokens=local_batch_tokens,
        accumulation_steps=request.config.optimization.gradient_accumulation_steps,
        world_size=context.world_size,
    )
    accounting.require_complete_windows(
        max_input_tokens=request.config.optimization.max_input_tokens,
        warmup_input_tokens=(
            request.config.optimization.warmup_input_tokens
            if request.config.optimization.use_cosine_scheduler
            else 0
        ),
    )
    paths = resolve_dataset_paths(
        request.config, request.config_path, request.data_root
    )
    preflight = preflight_data_capacity(paths, request.config)
    if context.is_rank_zero:
        run_directory.mkdir(parents=True)
    context.barrier()
    warm_start = _load_warm_start(request.warm_start_model_path)
    device = context.device(request.config.optimization.device)
    torch.manual_seed(request.config.optimization.seed)
    train_loader = RankStridedPileLoader(
        preflight.train_reader,
        batch_size=request.config.optimization.batch_size,
        context_length=request.config.model.context_length,
        rank=context.rank,
        world_size=context.world_size,
    )
    validation_batches = (
        validation_callback(preflight.validation_reader, request.config, device)
        if context.is_rank_zero
        else None
    )
    model = IFSParamOrbitNet(request.config.model).to(device)
    if request.config.optimization.use_bf16 and device.type == "cuda":
        model = model.to(dtype=torch.bfloat16)
    if warm_start is not None:
        apply_model_only_warm_start(model, warm_start)
        if context.is_rank_zero:
            print(
                f"event=warm_start source_checkpoint={warm_start.provenance['source_checkpoint_path']}",
                flush=True,
            )
    if context.is_rank_zero:
        parameter_dtype_trace(model)
    training_model = context.wrap_model(
        _training_model_for_optimization(model, request.config.optimization)
    )
    optimizer = AdamW(
        model.parameters(),
        lr=request.config.optimization.learning_rate,
        weight_decay=request.config.optimization.weight_decay,
    )
    scheduler = build_scheduler(
        request.config,
        optimizer,
        local_batch_tokens * context.world_size,
    )
    return DdpTrainingSetup(
        run_directory=run_directory,
        accounting=accounting,
        device=device,
        train_loader=train_loader,
        validation_batches=validation_batches,
        model=model,
        training_model=training_model,
        optimizer=optimizer,
        scheduler=scheduler,
        checkpoint_configuration=CheckpointConfiguration(
            directory=run_directory / "checkpoints",
            schedule=TokenThresholdSchedule(request.config.checkpoints.thresholds),
            save_full_resume=request.config.checkpoints.save_full_resume,
        ),
        validation_schedule=TokenValidationSchedule(
            request.config.optimization.validation_interval_tokens
        ),
        warm_start=warm_start,
    )
