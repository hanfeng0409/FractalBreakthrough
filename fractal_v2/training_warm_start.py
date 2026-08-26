from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import torch
from torch import nn


class WarmStartProvenance(TypedDict):
    source_checkpoint_path: str
    source_target_tokens: int | None
    source_actual_tokens: int | None


@dataclass(frozen=True, slots=True)
class WarmStartCheckpointError(ValueError):
    path: Path
    detail: str

    def __str__(self) -> str:
        return f"invalid model-only warm-start checkpoint {self.path}: {self.detail}"


@dataclass(frozen=True, slots=True)
class ModelOnlyWarmStart:
    model_state: dict[str, torch.Tensor]
    provenance: WarmStartProvenance


def load_model_only_warm_start(path: Path) -> ModelOnlyWarmStart:
    """Parse a readable model-only checkpoint without applying run-state continuation."""
    resolved_path = path.resolve()
    if not resolved_path.is_file():
        raise WarmStartCheckpointError(resolved_path, "file does not exist")
    payload = torch.load(resolved_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise WarmStartCheckpointError(resolved_path, "payload must be a mapping")
    if payload.get("format") != "fractal_v2.model_only.v1":
        raise WarmStartCheckpointError(
            resolved_path, "expected fractal_v2.model_only.v1"
        )
    raw_model_state = payload.get("model_state")
    if not isinstance(raw_model_state, dict):
        raise WarmStartCheckpointError(resolved_path, "model_state must be a mapping")
    model_state: dict[str, torch.Tensor] = {}
    for name, tensor in raw_model_state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise WarmStartCheckpointError(
                resolved_path, "model_state must map parameter names to tensors"
            )
        model_state[name] = tensor
    return ModelOnlyWarmStart(
        model_state=model_state,
        provenance={
            "source_checkpoint_path": str(resolved_path),
            "source_target_tokens": _optional_token_count(
                payload.get("target_tokens"), resolved_path, "target_tokens"
            ),
            "source_actual_tokens": _optional_token_count(
                payload.get("actual_tokens"), resolved_path, "actual_tokens"
            ),
        },
    )


def apply_model_only_warm_start(
    model: nn.Module, warm_start: ModelOnlyWarmStart
) -> None:
    """Load only the source model parameters into a newly initialized model."""
    model.load_state_dict(warm_start.model_state)


def _optional_token_count(
    value: int | bool | None, path: Path, field_name: str
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise WarmStartCheckpointError(
            path, f"{field_name} must be a non-negative integer"
        )
    return value
