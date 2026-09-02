from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import torch
from torch.optim import AdamW

from fractal_v2.fractal_lm.megatron_index import MegatronIndex, MegatronLogicalReader
from fractal_v2.fractal_lm.sequential_pile_loader import (
    SequentialPileLoader,
    TokenBatch,
)
from fractal_v2.fractal_lm.validation import ValidationResult
from fractal_v2.training_config import TrainingConfig


def build_optimizer(model: torch.nn.Module, config: TrainingConfig) -> AdamW:
    """AdamW with Megatron-style weight-decay grouping and configurable betas.

    Matrices (ndim >= 2, including tied embeddings) decay; vectors (norm
    gains and biases) do not.
    """
    optimization = config.optimization
    decay_parameters = [p for p in model.parameters() if p.ndim >= 2]
    other_parameters = [p for p in model.parameters() if p.ndim < 2]
    return AdamW(
        [
            {"params": decay_parameters, "weight_decay": optimization.weight_decay},
            {"params": other_parameters, "weight_decay": 0.0},
        ],
        lr=optimization.learning_rate,
        betas=(optimization.adam_beta1, optimization.adam_beta2),
    )


@dataclass(frozen=True, slots=True)
class TrainingRuntimeError(RuntimeError):
    detail: str

    def __str__(self) -> str:
        return self.detail


class LearningRateScheduleState(TypedDict):
    base_learning_rate: float
    minimum_learning_rate: float
    total_updates: int
    warmup_updates: int
    current_update: int


class OptimizerUpdateLearningRateSchedule:
    def __init__(
        self,
        optimizer: AdamW,
        base_learning_rate: float,
        minimum_learning_rate: float,
        total_updates: int,
        warmup_updates: int,
    ) -> None:
        self.optimizer = optimizer
        self.base_learning_rate = base_learning_rate
        self.minimum_learning_rate = minimum_learning_rate
        self.total_updates = total_updates
        self.warmup_updates = warmup_updates
        self.current_update = 0

    def set_for_update(self, update: int) -> float:
        if update < 1 or update > self.total_updates:
            raise TrainingRuntimeError(
                f"optimizer update {update} must be within 1..{self.total_updates}"
            )
        learning_rate = self._learning_rate_for(update)
        for parameter_group in self.optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        self.current_update = update
        return learning_rate

    def state_dict(self) -> LearningRateScheduleState:
        return {
            "base_learning_rate": self.base_learning_rate,
            "minimum_learning_rate": self.minimum_learning_rate,
            "total_updates": self.total_updates,
            "warmup_updates": self.warmup_updates,
            "current_update": self.current_update,
        }

    def load_state_dict(self, state: LearningRateScheduleState) -> None:
        expected = {
            "base_learning_rate": self.base_learning_rate,
            "minimum_learning_rate": self.minimum_learning_rate,
            "total_updates": self.total_updates,
            "warmup_updates": self.warmup_updates,
        }
        for key, expected_value in expected.items():
            if state[key] != expected_value:
                raise TrainingRuntimeError(
                    f"scheduler checkpoint {key}={state[key]!r} does not match "
                    f"requested config value {expected_value!r}"
                )
        current_update = state["current_update"]
        if not 0 <= current_update <= self.total_updates:
            raise TrainingRuntimeError(
                f"scheduler checkpoint current_update={current_update} must be "
                f"within 0..{self.total_updates}"
            )
        self.current_update = current_update

    def _learning_rate_for(self, update: int) -> float:
        if self.warmup_updates and update <= self.warmup_updates:
            return self.base_learning_rate * update / self.warmup_updates
        progress = (update - self.warmup_updates) / (
            self.total_updates - self.warmup_updates
        )
        return self.minimum_learning_rate + 0.5 * (
            self.base_learning_rate - self.minimum_learning_rate
        ) * (1.0 + math.cos(math.pi * progress))


def device_from_name(device_name: str) -> torch.device:
    if device_name == "cuda" and not torch.cuda.is_available():
        raise TrainingRuntimeError("CUDA was requested but is unavailable")
    return torch.device(device_name)


def build_reader(
    index_path: Path, shard_paths: tuple[Path, ...], vocab_size: int
) -> MegatronLogicalReader:
    return MegatronLogicalReader(
        index=MegatronIndex.from_path(index_path),
        shard_paths=tuple(sorted(shard_paths, key=Path.as_posix)),
        vocab_size=vocab_size,
    )


def build_loader(
    index_path: Path, shard_paths: tuple[Path, ...], config: TrainingConfig
) -> SequentialPileLoader:
    return SequentialPileLoader(
        build_reader(index_path, shard_paths, config.model.vocab_size),
        batch_size=config.optimization.batch_size,
        context_length=config.model.context_length,
    )


def validation_callback(
    reader: MegatronLogicalReader, config: TrainingConfig, device: torch.device
) -> Callable[[], tuple[TokenBatch, ...]]:
    def batches() -> tuple[TokenBatch, ...]:
        loader = SequentialPileLoader(
            reader,
            batch_size=config.optimization.batch_size,
            context_length=config.model.context_length,
        )
        return tuple(
            move_batch(loader.next_batch(), device)
            for _ in range(config.optimization.validation_batches)
        )

    return batches


def build_scheduler(
    config: TrainingConfig, optimizer: AdamW, tokens_per_batch: int
) -> OptimizerUpdateLearningRateSchedule | None:
    if not config.optimization.use_cosine_scheduler:
        return None
    tokens_per_optimizer_step = (
        tokens_per_batch * config.optimization.gradient_accumulation_steps
    )
    total_updates = config.optimization.max_input_tokens // tokens_per_optimizer_step
    warmup_updates = (
        config.optimization.warmup_input_tokens // tokens_per_optimizer_step
    )
    if warmup_updates >= total_updates:
        raise TrainingRuntimeError(
            "cosine scheduling requires at least one update after warmup"
        )
    return OptimizerUpdateLearningRateSchedule(
        optimizer=optimizer,
        base_learning_rate=config.optimization.learning_rate,
        minimum_learning_rate=config.optimization.cosine_min_learning_rate,
        total_updates=total_updates,
        warmup_updates=warmup_updates,
    )


def autocast_context(config: TrainingConfig, device: torch.device):
    if config.optimization.use_bf16 and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def move_batch(batch: TokenBatch, device: torch.device) -> TokenBatch:
    return TokenBatch(
        input_ids=batch.input_ids.to(device),
        labels=batch.labels.to(device),
        input_token_count=batch.input_token_count,
    )


def require_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise TrainingRuntimeError(f"{name} is not finite")


def curve_row(
    step: int,
    tokens_seen: int,
    learning_rate: float,
    train_loss: float,
    validation: ValidationResult | None,
    event: str,
    validation_targets: tuple[int, ...],
    checkpoint_targets: tuple[int, ...],
) -> tuple[int, int, float, float, float | str, float | str, str, str, str]:
    target_text = ";".join(str(target) for target in validation_targets)
    checkpoint_text = ";".join(str(target) for target in checkpoint_targets)
    if validation is None:
        return (
            step,
            tokens_seen,
            learning_rate,
            train_loss,
            "",
            "",
            event,
            target_text,
            checkpoint_text,
        )
    return (
        step,
        tokens_seen,
        learning_rate,
        train_loss,
        validation.loss,
        validation.perplexity,
        event,
        target_text,
        checkpoint_text,
    )
