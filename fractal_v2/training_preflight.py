from __future__ import annotations

from dataclasses import dataclass

from fractal_v2.fractal_lm.megatron_index import MegatronLogicalReader
from fractal_v2.training_config import ResolvedDatasetPaths, TrainingConfig
from fractal_v2.training_helpers import build_reader


@dataclass(frozen=True, slots=True)
class DataCapacityError(RuntimeError):
    split_name: str
    required_token_count: int
    available_token_count: int

    def __str__(self) -> str:
        return (
            f"{self.split_name} data capacity is insufficient: required "
            f"{self.required_token_count} logical tokens, available "
            f"{self.available_token_count}"
        )


@dataclass(frozen=True, slots=True)
class DatasetSplitReuseError(RuntimeError):
    def __str__(self) -> str:
        return (
            "training and validation datasets must use distinct index and shard files"
        )


@dataclass(frozen=True, slots=True)
class DataPreflight:
    train_reader: MegatronLogicalReader
    validation_reader: MegatronLogicalReader


def preflight_data_capacity(
    paths: ResolvedDatasetPaths, config: TrainingConfig
) -> DataPreflight:
    """Open and validate both configured streams before constructing a model."""
    if _reuses_training_data(paths):
        raise DatasetSplitReuseError()
    train_reader = build_reader(
        paths.train_index_path, paths.train_shard_paths, config.model.vocab_size
    )
    validation_reader = build_reader(
        paths.validation_index_path,
        paths.validation_shard_paths,
        config.model.vocab_size,
    )
    _require_capacity(
        "train",
        config.optimization.max_input_tokens + 1,
        sum(train_reader.index.sequence_lengths),
    )
    _require_capacity(
        "validation",
        (
            config.optimization.validation_batches
            * config.optimization.batch_size
            * config.model.context_length
            + 1
        ),
        sum(validation_reader.index.sequence_lengths),
    )
    return DataPreflight(
        train_reader=train_reader,
        validation_reader=validation_reader,
    )


def _reuses_training_data(paths: ResolvedDatasetPaths) -> bool:
    train_paths = {paths.train_index_path, *paths.train_shard_paths}
    validation_paths = {paths.validation_index_path, *paths.validation_shard_paths}
    return bool(train_paths & validation_paths)


def _require_capacity(
    split_name: str, required_token_count: int, available_token_count: int
) -> None:
    if available_token_count < required_token_count:
        raise DataCapacityError(
            split_name=split_name,
            required_token_count=required_token_count,
            available_token_count=available_token_count,
        )
