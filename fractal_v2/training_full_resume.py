from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from fractal_v2.fractal_lm.sequential_pile_loader import SequentialPileLoaderState
from fractal_v2.fractal_lm.validation import ValidationResult
from fractal_v2.training_artifacts import checkpoint_metadata
from fractal_v2.training_config import TrainingConfig
from fractal_v2.training_helpers import (
    OptimizerUpdateLearningRateSchedule,
    TrainingRuntimeError,
)


@dataclass(frozen=True, slots=True)
class FullResumeCheckpoint:
    path: Path
    model_state: dict[str, Any]
    optimizer_state: dict[str, Any]
    scheduler_state: dict[str, Any] | None
    step: int
    tokens_seen: int
    next_threshold_index: int
    loader_state: SequentialPileLoaderState
    rng_state: torch.Tensor


@dataclass(frozen=True, slots=True)
class FullResumeCheckpointError(TrainingRuntimeError):
    path: Path
    detail: str

    def __str__(self) -> str:
        return f"invalid full-resume checkpoint {self.path}: {self.detail}"


def load_full_resume_checkpoint(
    path: Path,
    *,
    expected_config: TrainingConfig,
    config_path: Path,
) -> FullResumeCheckpoint:
    resolved_path = path.expanduser().resolve()
    try:
        payload = torch.load(resolved_path, map_location="cpu", weights_only=True)
    except FileNotFoundError as error:
        raise FullResumeCheckpointError(resolved_path, "file does not exist") from error
    except Exception as error:  # pragma: no cover - preserves torch's parse failure detail
        raise FullResumeCheckpointError(resolved_path, str(error)) from error
    if not isinstance(payload, dict):
        raise FullResumeCheckpointError(resolved_path, "payload must be a dictionary")
    if payload.get("format") != "fractal_v2.full_resume.v1":
        raise FullResumeCheckpointError(
            resolved_path,
            "format must be fractal_v2.full_resume.v1",
        )
    required_keys = {
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "step",
        "tokens_seen",
        "next_threshold_index",
        "loader_state",
        "rng_state",
        "model_config",
    }
    missing_keys = sorted(required_keys.difference(payload))
    if missing_keys:
        raise FullResumeCheckpointError(
            resolved_path,
            f"missing required keys: {', '.join(missing_keys)}",
        )
    expected_model_config = checkpoint_metadata(
        expected_config,
        config_path,
        ValidationResult(loss=0.0, perplexity=1.0, input_token_count=0),
    ).model_config
    if payload["model_config"] != expected_model_config:
        raise FullResumeCheckpointError(
            resolved_path,
            "model_config does not match the requested training config",
        )
    model_state = payload["model_state"]
    optimizer_state = payload["optimizer_state"]
    scheduler_state = payload["scheduler_state"]
    if not isinstance(model_state, dict):
        raise FullResumeCheckpointError(resolved_path, "model_state must be a dict")
    if not isinstance(optimizer_state, dict):
        raise FullResumeCheckpointError(resolved_path, "optimizer_state must be a dict")
    if scheduler_state is not None and not isinstance(scheduler_state, dict):
        raise FullResumeCheckpointError(
            resolved_path,
            "scheduler_state must be a dict or null",
        )
    step = _non_negative_int(payload, "step", resolved_path)
    tokens_seen = _non_negative_int(payload, "tokens_seen", resolved_path)
    next_threshold_index = _non_negative_int(
        payload,
        "next_threshold_index",
        resolved_path,
    )
    loader_state_payload = payload["loader_state"]
    if not isinstance(loader_state_payload, dict):
        raise FullResumeCheckpointError(resolved_path, "loader_state must be a dict")
    try:
        loader_state = SequentialPileLoaderState.from_dict(loader_state_payload)
    except Exception as error:
        raise FullResumeCheckpointError(
            resolved_path,
            f"invalid loader_state: {error}",
        ) from error
    rng_state = payload["rng_state"]
    if not isinstance(rng_state, torch.Tensor) or rng_state.dtype != torch.uint8:
        raise FullResumeCheckpointError(
            resolved_path,
            "rng_state must be a torch.uint8 tensor",
        )
    return FullResumeCheckpoint(
        path=resolved_path,
        model_state=model_state,
        optimizer_state=optimizer_state,
        scheduler_state=scheduler_state,
        step=step,
        tokens_seen=tokens_seen,
        next_threshold_index=next_threshold_index,
        loader_state=loader_state,
        rng_state=rng_state,
    )


def apply_full_resume_checkpoint(
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: OptimizerUpdateLearningRateSchedule | None,
    checkpoint: FullResumeCheckpoint,
) -> None:
    model.load_state_dict(checkpoint.model_state)
    optimizer.load_state_dict(checkpoint.optimizer_state)
    if scheduler is None:
        if checkpoint.scheduler_state is not None:
            raise FullResumeCheckpointError(
                checkpoint.path,
                "checkpoint has scheduler_state but requested config disables scheduler",
            )
    else:
        if checkpoint.scheduler_state is None:
            raise FullResumeCheckpointError(
                checkpoint.path,
                "checkpoint lacks scheduler_state but requested config enables scheduler",
            )
        scheduler.load_state_dict(checkpoint.scheduler_state)
    torch.set_rng_state(checkpoint.rng_state)


def _non_negative_int(payload: dict[str, Any], key: str, path: Path) -> int:
    value = payload[key]
    if not isinstance(value, int) or value < 0:
        raise FullResumeCheckpointError(path, f"{key} must be a non-negative int")
    return value
