from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from fractal_v2.fractal_lm.checkpointing import CheckpointMetadata
from fractal_v2.fractal_lm.model_k16_l4 import Architecture, ScanAlgorithm, ScanMode
from fractal_v2.fractal_lm.validation import ValidationResult
from fractal_v2.training_config import TrainingConfig
from fractal_v2.training_warm_start import WarmStartProvenance


@dataclass(frozen=True, slots=True)
class TrainingSummary:
    step: int
    tokens_seen: int
    train_loss: float
    validation_loss: float
    validation_perplexity: float


@dataclass(frozen=True, slots=True)
class ManifestRequest:
    run_directory: Path
    config: TrainingConfig
    config_path: Path
    summary: TrainingSummary
    warm_start: WarmStartProvenance | None = None


class ModelMetadata(TypedDict):
    vocab_size: int
    context_length: int
    d_model: int
    layers: int
    n_ops: int
    levels: int
    scan_chunk_size: int
    operator_group_size: int | None
    scan_mode: ScanMode
    scan_heads: int
    scan_algorithm: ScanAlgorithm
    tie_word_embeddings: bool
    architecture: Architecture
    state_feedback: bool
    chunk_state_update: str
    norm_type: str
    ffn_type: str


class ValidationMetadata(TypedDict):
    loss: float
    perplexity: float
    input_token_count: int


class RunMetadata(TypedDict):
    config_path: str
    dataset_repository: str
    dataset_revision: str
    tokenizer_repository: str
    tokenizer_revision: str
    warm_start: WarmStartProvenance | None


class ManifestResult(TypedDict):
    step: int
    tokens_seen: int
    train_loss: float
    validation_loss: float
    validation_perplexity: float


class RunManifest(TypedDict):
    format: str
    model: ModelMetadata
    data: RunMetadata
    result: ManifestResult


def checkpoint_metadata(
    config: TrainingConfig,
    config_path: Path,
    validation: ValidationResult,
    warm_start: WarmStartProvenance | None = None,
) -> CheckpointMetadata[ModelMetadata, ValidationMetadata, RunMetadata]:
    """Build serializable model, validation, and provenance metadata for a checkpoint."""
    model = config.model
    return CheckpointMetadata(
        model_config={
            "vocab_size": model.vocab_size,
            "context_length": model.context_length,
            "d_model": model.d_model,
            "layers": model.layers,
            "n_ops": model.n_ops,
            "levels": model.levels,
            "scan_chunk_size": model.scan_chunk_size,
            "operator_group_size": model.operator_group_size,
            "scan_mode": model.scan_mode,
            "scan_heads": model.scan_heads,
            "scan_algorithm": model.scan_algorithm,
            "tie_word_embeddings": model.tie_word_embeddings,
            "architecture": model.architecture,
            "state_feedback": model.state_feedback,
            "chunk_state_update": model.chunk_state_update,
            "norm_type": model.norm_type,
            "ffn_type": model.ffn_type,
        },
        validation_metadata={
            "loss": validation.loss,
            "perplexity": validation.perplexity,
            "input_token_count": validation.input_token_count,
        },
        run_metadata={
            "config_path": str(config_path.resolve()),
            "dataset_repository": config.data.repository,
            "dataset_revision": config.data.revision,
            "tokenizer_repository": config.tokenizer.repository,
            "tokenizer_revision": config.tokenizer.revision,
            "warm_start": warm_start,
        },
    )


def write_manifest(request: ManifestRequest) -> None:
    """Write one immutable run manifest after bounded training has completed."""
    metadata = checkpoint_metadata(
        request.config,
        request.config_path,
        ValidationResult(
            loss=request.summary.validation_loss,
            perplexity=request.summary.validation_perplexity,
            input_token_count=0,
        ),
        request.warm_start,
    )
    manifest: RunManifest = {
        "format": "fractal_v2.training_run.v1",
        "model": metadata.model_config,
        "data": metadata.run_metadata,
        "result": {
            "step": request.summary.step,
            "tokens_seen": request.summary.tokens_seen,
            "train_loss": request.summary.train_loss,
            "validation_loss": request.summary.validation_loss,
            "validation_perplexity": request.summary.validation_perplexity,
        },
    }
    with (request.run_directory / "manifest.json").open(
        "x", encoding="utf-8"
    ) as manifest_file:
        json.dump(manifest, manifest_file, indent=2, sort_keys=True)
