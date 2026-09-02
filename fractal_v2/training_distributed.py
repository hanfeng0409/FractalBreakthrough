from __future__ import annotations

import os
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

import torch
from torch import distributed, nn
from torch.nn.parallel import DistributedDataParallel

from fractal_v2.fractal_lm.validation import ValidationResult
from fractal_v2.training_helpers import TrainingRuntimeError


@dataclass(frozen=True, slots=True)
class GlobalTokenAccounting:
    local_batch_tokens: int
    accumulation_steps: int
    world_size: int

    def __post_init__(self) -> None:
        for field_name, value in (
            ("local_batch_tokens", self.local_batch_tokens),
            ("accumulation_steps", self.accumulation_steps),
            ("world_size", self.world_size),
        ):
            if value <= 0:
                raise TrainingRuntimeError(f"{field_name} must be positive")

    @property
    def tokens_per_optimizer_step(self) -> int:
        return self.local_batch_tokens * self.accumulation_steps * self.world_size

    def require_complete_windows(
        self, *, max_input_tokens: int, warmup_input_tokens: int
    ) -> None:
        if max_input_tokens < self.tokens_per_optimizer_step:
            raise TrainingRuntimeError(
                "max_input_tokens must cover one complete distributed optimizer window"
            )
        if max_input_tokens % self.tokens_per_optimizer_step != 0:
            raise TrainingRuntimeError(
                "max_input_tokens must cover complete distributed optimizer windows"
            )
        if warmup_input_tokens % self.tokens_per_optimizer_step != 0:
            raise TrainingRuntimeError(
                "warmup_input_tokens must align to complete distributed optimizer windows"
            )


@dataclass(frozen=True, slots=True)
class DistributedTrainingModel:
    module: nn.Module
    ddp_module: DistributedDataParallel | None

    def gradient_sync_context(
        self, *, is_final_microstep: bool
    ) -> AbstractContextManager[None]:
        if self.ddp_module is not None and not is_final_microstep:
            return self.ddp_module.no_sync()
        return nullcontext()


@dataclass(frozen=True, slots=True)
class DistributedTrainingContext:
    local_rank: int
    rank: int
    world_size: int
    backend: str | None
    owns_process_group: bool

    @classmethod
    def from_environment(cls, device_name: str) -> DistributedTrainingContext:
        local_rank = _environment_integer("LOCAL_RANK", default=0)
        rank = _environment_integer("RANK", default=0)
        world_size = _environment_integer("WORLD_SIZE", default=1)
        _require_rank_range(local_rank, rank, world_size)
        if world_size == 1:
            return cls(
                local_rank=local_rank,
                rank=rank,
                world_size=world_size,
                backend=None,
                owns_process_group=False,
            )

        backend = "nccl" if device_name == "cuda" else "gloo"
        if backend == "nccl":
            if not torch.cuda.is_available():
                raise TrainingRuntimeError("CUDA was requested but is unavailable")
            torch.cuda.set_device(local_rank)
        if distributed.is_initialized():
            _require_initialized_group_matches(rank, world_size)
            owns_process_group = False
        else:
            if backend == "nccl":
                distributed.init_process_group(
                    backend=backend,
                    init_method="env://",
                    device_id=torch.device("cuda", local_rank),
                )
            else:
                distributed.init_process_group(backend=backend, init_method="env://")
            owns_process_group = True
        return cls(
            local_rank=local_rank,
            rank=rank,
            world_size=world_size,
            backend=backend,
            owns_process_group=owns_process_group,
        )

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_rank_zero(self) -> bool:
        return self.rank == 0

    def device(self, configured_device_name: str) -> torch.device:
        if self.backend == "nccl":
            return torch.device(configured_device_name, self.local_rank)
        return torch.device(configured_device_name)

    def wrap_model(self, module: nn.Module) -> DistributedTrainingModel:
        if not self.is_distributed:
            return DistributedTrainingModel(module=module, ddp_module=None)
        if self.backend == "nccl":
            ddp_module = DistributedDataParallel(
                module,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
            )
        else:
            ddp_module = DistributedDataParallel(module)
        return DistributedTrainingModel(module=ddp_module, ddp_module=ddp_module)

    def aggregate_train_metrics(
        self,
        *,
        loss_numerator: float,
        token_count: int,
        device: torch.device,
    ) -> tuple[float, int]:
        totals = torch.tensor(
            (loss_numerator, float(token_count)),
            dtype=torch.float64,
            device=device,
        )
        if self.is_distributed:
            distributed.all_reduce(totals, op=distributed.ReduceOp.SUM)
        return float(totals[0].item()), int(totals[1].item())

    def broadcast_validation(
        self,
        validation: ValidationResult | None,
        device: torch.device,
    ) -> ValidationResult:
        values = torch.zeros(3, dtype=torch.float64, device=device)
        if self.is_rank_zero:
            if validation is None:
                raise TrainingRuntimeError("rank zero must produce validation metrics")
            values[0] = validation.loss
            values[1] = validation.perplexity
            values[2] = validation.input_token_count
        if self.is_distributed:
            distributed.broadcast(values, src=0)
        return ValidationResult(
            loss=float(values[0].item()),
            perplexity=float(values[1].item()),
            input_token_count=int(values[2].item()),
        )

    def barrier(self) -> None:
        if self.is_distributed:
            distributed.barrier()

    def close(self) -> None:
        if self.owns_process_group:
            distributed.destroy_process_group()


def _environment_integer(name: str, *, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError as error:
        raise TrainingRuntimeError(f"{name} must be an integer") from error


def _require_rank_range(local_rank: int, rank: int, world_size: int) -> None:
    if world_size <= 0:
        raise TrainingRuntimeError("WORLD_SIZE must be positive")
    if not 0 <= rank < world_size:
        raise TrainingRuntimeError("RANK must be within WORLD_SIZE")
    if local_rank < 0:
        raise TrainingRuntimeError("LOCAL_RANK must be non-negative")


def _require_initialized_group_matches(rank: int, world_size: int) -> None:
    if distributed.get_rank() != rank:
        raise TrainingRuntimeError("initialized process group rank differs from RANK")
    if distributed.get_world_size() != world_size:
        raise TrainingRuntimeError(
            "initialized process group size differs from WORLD_SIZE"
        )
