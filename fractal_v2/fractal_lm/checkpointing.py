from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Generic, TypeVar

from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from fractal_v2.fractal_lm import checkpoint_io as _checkpoint_io
from fractal_v2.fractal_lm.sequential_pile_loader import SequentialPileLoaderState

CheckpointAlreadyExistsError = _checkpoint_io.CheckpointAlreadyExistsError

DEFAULT_TOKEN_THRESHOLDS: Final = (
    500_000_000,
    1_000_000_000,
    2_000_000_000,
    4_000_000_000,
    8_000_000_000,
)

ModelConfigT = TypeVar("ModelConfigT")
ValidationMetadataT = TypeVar("ValidationMetadataT")
RunMetadataT = TypeVar("RunMetadataT")
RngStateT = TypeVar("RngStateT")


@dataclass(frozen=True, slots=True)
class CheckpointConfigurationError(ValueError):
    field_name: str
    value: int
    detail: str

    def __str__(self) -> str:
        return f"invalid {self.field_name}={self.value}: {self.detail}"


@dataclass(frozen=True, slots=True)
class TokenThresholdSchedule:
    thresholds: tuple[int, ...] = DEFAULT_TOKEN_THRESHOLDS

    def __post_init__(self) -> None:
        previous_threshold = 0
        for threshold in self.thresholds:
            if threshold <= 0:
                raise CheckpointConfigurationError(
                    field_name="threshold",
                    value=threshold,
                    detail="must be positive",
                )
            if threshold <= previous_threshold:
                raise CheckpointConfigurationError(
                    field_name="threshold",
                    value=threshold,
                    detail="must be strictly increasing",
                )
            previous_threshold = threshold

    def crossed_thresholds(
        self, *, tokens_seen: int, next_threshold_index: int
    ) -> tuple[int, ...]:
        if tokens_seen < 0:
            raise CheckpointConfigurationError(
                field_name="tokens_seen",
                value=tokens_seen,
                detail="must be non-negative",
            )
        if not 0 <= next_threshold_index <= len(self.thresholds):
            raise CheckpointConfigurationError(
                field_name="next_threshold_index",
                value=next_threshold_index,
                detail="must index a threshold or the completed schedule",
            )

        current_index = next_threshold_index
        crossed_thresholds: list[int] = []
        while (
            current_index < len(self.thresholds)
            and self.thresholds[current_index] <= tokens_seen
        ):
            crossed_thresholds.append(self.thresholds[current_index])
            current_index += 1
        return tuple(crossed_thresholds)


@dataclass(frozen=True, slots=True)
class CheckpointConfiguration:
    directory: Path
    schedule: TokenThresholdSchedule = TokenThresholdSchedule()
    save_full_resume: bool = True


@dataclass(frozen=True, slots=True)
class CheckpointMetadata(Generic[ModelConfigT, ValidationMetadataT, RunMetadataT]):
    model_config: ModelConfigT
    validation_metadata: ValidationMetadataT
    run_metadata: RunMetadataT


@dataclass(frozen=True, slots=True)
class TrainingCheckpointState(Generic[RngStateT]):
    model: nn.Module
    optimizer: Optimizer
    scheduler: LRScheduler | None
    step: int
    tokens_seen: int
    next_threshold_index: int
    loader_state: SequentialPileLoaderState
    rng_state: RngStateT

    def __post_init__(self) -> None:
        if self.step < 0:
            raise CheckpointConfigurationError(
                field_name="step",
                value=self.step,
                detail="must be non-negative",
            )
        if self.tokens_seen < 0:
            raise CheckpointConfigurationError(
                field_name="tokens_seen",
                value=self.tokens_seen,
                detail="must be non-negative",
            )


@dataclass(frozen=True, slots=True)
class CheckpointRequest(
    Generic[
        ModelConfigT,
        ValidationMetadataT,
        RunMetadataT,
        RngStateT,
    ]
):
    configuration: CheckpointConfiguration
    metadata: CheckpointMetadata[ModelConfigT, ValidationMetadataT, RunMetadataT]
    state: TrainingCheckpointState[RngStateT]
    optimizer_step_succeeded: bool


@dataclass(frozen=True, slots=True)
class SavedCheckpoint:
    path: Path
    target_tokens: int
    actual_tokens: int


@dataclass(frozen=True, slots=True)
class CheckpointResult:
    next_threshold_index: int
    model_only_checkpoints: tuple[SavedCheckpoint, ...]
    full_resume_checkpoint: SavedCheckpoint | None


def save_after_optimizer_step(
    request: CheckpointRequest[
        ModelConfigT,
        ValidationMetadataT,
        RunMetadataT,
        RngStateT,
    ],
) -> CheckpointResult:
    if not request.optimizer_step_succeeded:
        return CheckpointResult(
            next_threshold_index=request.state.next_threshold_index,
            model_only_checkpoints=(),
            full_resume_checkpoint=None,
        )

    crossed_thresholds = request.configuration.schedule.crossed_thresholds(
        tokens_seen=request.state.tokens_seen,
        next_threshold_index=request.state.next_threshold_index,
    )
    if not crossed_thresholds:
        return CheckpointResult(
            next_threshold_index=request.state.next_threshold_index,
            model_only_checkpoints=(),
            full_resume_checkpoint=None,
        )

    model_paths = tuple(
        _checkpoint_io.checkpoint_path(
            request.configuration.directory, "model", threshold
        )
        for threshold in crossed_thresholds
    )
    latest_target = crossed_thresholds[-1]
    next_threshold_index = request.state.next_threshold_index + len(crossed_thresholds)
    resume_path = (
        _checkpoint_io.checkpoint_path(
            request.configuration.directory, "resume", latest_target
        )
        if request.configuration.save_full_resume
        else None
    )
    paths_to_create = (
        *model_paths,
        *(path for path in (resume_path,) if path is not None),
    )
    _checkpoint_io.require_paths_absent(paths_to_create)

    model_only_checkpoints: list[SavedCheckpoint] = []
    for threshold, path in zip(crossed_thresholds, model_paths, strict=True):
        _checkpoint_io.write_new_checkpoint(
            path,
            {
                "format": "fractal_v2.model_only.v1",
                "target_tokens": threshold,
                "actual_tokens": request.state.tokens_seen,
                "model_state": request.state.model.state_dict(),
                "model_config": request.metadata.model_config,
                "validation_metadata": request.metadata.validation_metadata,
                "run_metadata": request.metadata.run_metadata,
            },
        )
        model_only_checkpoints.append(
            SavedCheckpoint(
                path=path,
                target_tokens=threshold,
                actual_tokens=request.state.tokens_seen,
            )
        )

    full_resume_checkpoint = None
    if resume_path is not None:
        scheduler_state = (
            request.state.scheduler.state_dict()
            if request.state.scheduler is not None
            else None
        )
        _checkpoint_io.write_new_checkpoint(
            resume_path,
            {
                "format": "fractal_v2.full_resume.v1",
                "target_tokens": latest_target,
                "actual_tokens": request.state.tokens_seen,
                "tokens_seen": request.state.tokens_seen,
                "model_state": request.state.model.state_dict(),
                "optimizer_state": request.state.optimizer.state_dict(),
                "scheduler_state": scheduler_state,
                "step": request.state.step,
                "next_threshold_index": next_threshold_index,
                "loader_state": request.state.loader_state.to_dict(),
                "model_config": request.metadata.model_config,
                "validation_metadata": request.metadata.validation_metadata,
                "run_metadata": request.metadata.run_metadata,
                "rng_state": request.state.rng_state,
            },
        )
        full_resume_checkpoint = SavedCheckpoint(
            path=resume_path,
            target_tokens=latest_target,
            actual_tokens=request.state.tokens_seen,
        )

    return CheckpointResult(
        next_threshold_index=next_threshold_index,
        model_only_checkpoints=tuple(model_only_checkpoints),
        full_resume_checkpoint=full_resume_checkpoint,
    )
