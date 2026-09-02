from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from fractal_v2.fractal_lm.model_k16_l4 import (
    Architecture,
    ChunkStateUpdate,
    FFNType,
    ModelK16L4Config,
    NormType,
    ScanAlgorithm,
    ScanMode,
)
from fractal_v2.training_config_parse import (
    JsonValue,
    TrainingConfigError,
    _boolean,
    _mapping,
    _nonnegative_float,
    _nonnegative_integer,
    _only_fields,
    _optional_nonnegative_integer,
    _optional_positive_integer,
    _optional_positive_integer_or_none,
    _optional_unit_interval_float,
    _paths,
    _positive_float,
    _positive_integer,
    _positive_integer_tuple,
    _required,
    _string,
)

LONG_TRAINING_TOKEN_LIMIT: Final = 10_000_000
RegionalCompileMode = Literal["none", "nested_block"]
ParameterDtype = Literal["float32", "bfloat16"]


@dataclass(frozen=True, slots=True)
class LongTrainingNotAllowedError(ValueError):
    max_input_tokens: int

    def __str__(self) -> str:
        return (
            f"max_input_tokens={self.max_input_tokens} exceeds "
            f"{LONG_TRAINING_TOKEN_LIMIT}; pass --allow-long-training to continue"
        )


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    repository: str
    revision: str
    train_index_path: Path
    train_shard_paths: tuple[Path, ...]
    validation_index_path: Path
    validation_shard_paths: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class TokenizerConfig:
    repository: str
    revision: str


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    batch_size: int
    gradient_accumulation_steps: int
    max_input_tokens: int
    learning_rate: float
    weight_decay: float
    adam_beta1: float
    adam_beta2: float
    max_grad_norm: float
    validation_batches: int
    validation_interval_steps: int
    validation_interval_tokens: int
    progress_interval_steps: int
    warmup_input_tokens: int
    use_cosine_scheduler: bool
    cosine_min_learning_rate: float
    use_bf16: bool
    parameter_dtype: ParameterDtype
    compile_model: bool
    regional_compile: RegionalCompileMode
    device: str
    seed: int


@dataclass(frozen=True, slots=True)
class CheckpointConfig:
    thresholds: tuple[int, ...]
    save_full_resume: bool


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    model: ModelK16L4Config
    data: DatasetConfig
    tokenizer: TokenizerConfig
    optimization: OptimizationConfig
    checkpoints: CheckpointConfig


@dataclass(frozen=True, slots=True)
class ResolvedDatasetPaths:
    train_index_path: Path
    train_shard_paths: tuple[Path, ...]
    validation_index_path: Path
    validation_shard_paths: tuple[Path, ...]


def load_training_config(config_path: Path) -> TrainingConfig:
    """Parse a complete causal-LM JSON configuration without opening dataset files."""
    resolved_path = config_path.resolve()
    raw_value: JsonValue = json.loads(resolved_path.read_text(encoding="utf-8"))
    root = _mapping(raw_value, resolved_path, "root")
    _only_fields(
        root,
        resolved_path,
        "root",
        {"model", "data", "tokenizer", "optimization", "checkpoints"},
    )
    model = _model_config(
        _mapping(_required(root, "model", resolved_path), resolved_path, "model"),
        resolved_path,
    )
    return TrainingConfig(
        model=model,
        data=_dataset_config(
            _mapping(_required(root, "data", resolved_path), resolved_path, "data"),
            resolved_path,
        ),
        tokenizer=_tokenizer_config(
            _mapping(
                _required(root, "tokenizer", resolved_path), resolved_path, "tokenizer"
            ),
            resolved_path,
        ),
        optimization=_optimization_config(
            _mapping(
                _required(root, "optimization", resolved_path),
                resolved_path,
                "optimization",
            ),
            resolved_path,
            model.context_length,
        ),
        checkpoints=_checkpoint_config(
            _mapping(
                _required(root, "checkpoints", resolved_path),
                resolved_path,
                "checkpoints",
            ),
            resolved_path,
        ),
    )


def resolve_dataset_paths(
    config: TrainingConfig, config_path: Path, data_root: Path | None
) -> ResolvedDatasetPaths:
    """Resolve relative data paths against an explicit data root or the config directory."""
    base_path = data_root.resolve() if data_root else config_path.resolve().parent
    return ResolvedDatasetPaths(
        train_index_path=(base_path / config.data.train_index_path).resolve(),
        train_shard_paths=tuple(
            (base_path / path).resolve() for path in config.data.train_shard_paths
        ),
        validation_index_path=(base_path / config.data.validation_index_path).resolve(),
        validation_shard_paths=tuple(
            (base_path / path).resolve() for path in config.data.validation_shard_paths
        ),
    )


def require_long_training_confirmation(
    config: TrainingConfig, allow_long_training: bool
) -> None:
    """Require an explicit acknowledgement for large local token budgets."""
    if (
        config.optimization.max_input_tokens > LONG_TRAINING_TOKEN_LIMIT
        and not allow_long_training
    ):
        raise LongTrainingNotAllowedError(config.optimization.max_input_tokens)


def _model_config(data: dict[str, JsonValue], path: Path) -> ModelK16L4Config:
    _only_fields(
        data,
        path,
        "model",
        {
            "vocab_size",
            "context_length",
            "d_model",
            "layers",
            "n_ops",
            "levels",
            "scan_chunk_size",
            "operator_group_size",
            "scan_mode",
            "scan_heads",
            "scan_algorithm",
            "tie_word_embeddings",
            "architecture",
            "state_feedback",
            "chunk_state_update",
            "norm_type",
            "ffn_type",
            "direction_codebook_size",
            "transformer_every",
            "block_pattern",
        },
    )
    values = tuple(
        _positive_integer(data, name, path, "model")
        for name in (
            "vocab_size",
            "context_length",
            "d_model",
            "layers",
            "n_ops",
            "levels",
        )
    )
    scan_mode = _scan_mode(data, path)
    architecture = _architecture(data, path)
    return ModelK16L4Config(
        *values,
        scan_chunk_size=_optional_positive_integer(
            data, "scan_chunk_size", path, "model", 64
        ),
        operator_group_size=_optional_positive_integer_or_none(
            data, "operator_group_size", path, "model"
        ),
        scan_mode=scan_mode,
        scan_heads=_optional_positive_integer(data, "scan_heads", path, "model", 1),
        scan_algorithm=_scan_algorithm(data, path),
        tie_word_embeddings=_boolean(data, "tie_word_embeddings", path, "model")
        if "tie_word_embeddings" in data
        else False,
        architecture=architecture,
        state_feedback=_boolean(data, "state_feedback", path, "model")
        if "state_feedback" in data
        else True,
        chunk_state_update=_chunk_state_update(data, path),
        norm_type=_norm_type(data, path),
        ffn_type=_ffn_type(data, path),
        direction_codebook_size=_nonnegative_integer(
            data, "direction_codebook_size", path, "model"
        )
        if "direction_codebook_size" in data
        else 0,
        transformer_every=_nonnegative_integer(data, "transformer_every", path, "model")
        if "transformer_every" in data
        else 0,
        block_pattern=_string(data, "block_pattern", path, "model")
        if "block_pattern" in data
        else "",
    )


def _norm_type(data: dict[str, JsonValue], path: Path) -> NormType:
    if "norm_type" not in data:
        return "layernorm"
    value = _string(data, "norm_type", path, "model")
    match value:
        case "layernorm":
            return "layernorm"
        case "rmsnorm":
            return "rmsnorm"
        case unsupported:
            raise TrainingConfigError(path, "model.norm_type", f"unsupported norm_type {unsupported}")


def _ffn_type(data: dict[str, JsonValue], path: Path) -> FFNType:
    if "ffn_type" not in data:
        return "gelu"
    value = _string(data, "ffn_type", path, "model")
    match value:
        case "gelu":
            return "gelu"
        case "swiglu":
            return "swiglu"
        case unsupported:
            raise TrainingConfigError(path, "model.ffn_type", f"unsupported ffn_type {unsupported}")


def _chunk_state_update(data: dict[str, JsonValue], path: Path) -> ChunkStateUpdate:
    if "chunk_state_update" not in data:
        return "token_composed"
    value = _string(data, "chunk_state_update", path, "model")
    match value:
        case "token_composed":
            return "token_composed"
        case "single":
            return "single"
        case unsupported:
            raise TrainingConfigError(path, "model.chunk_state_update", f"unsupported chunk_state_update {unsupported}")


def _architecture(data: dict[str, JsonValue], path: Path) -> Architecture:
    if "architecture" not in data:
        return "ifs_orbit"
    value = _string(data, "architecture", path, "model")
    match value:
        case "ifs_orbit":
            return "ifs_orbit"
        case "transformer_pp":
            return "transformer_pp"
        case "ifs_orbit_hybrid":
            return "ifs_orbit_hybrid"
        case "ifs_orbit_static_lib":
            return "ifs_orbit_static_lib"
        case "mamba_official":
            return "mamba_official"
        case unsupported:
            raise TrainingConfigError(path, "model.architecture", f"unsupported architecture {unsupported}")


def _scan_mode(data: dict[str, JsonValue], path: Path) -> ScanMode:
    if "scan_mode" not in data:
        return "dense"
    value = _string(data, "scan_mode", path, "model")
    match value:
        case "dense":
            return "dense"
        case "block_diagonal_d_model":
            return "block_diagonal_d_model"
        case unsupported:
            raise TrainingConfigError(
                path,
                "model.scan_mode",
                f"unsupported mode {unsupported}",
            )


def _scan_algorithm(data: dict[str, JsonValue], path: Path) -> ScanAlgorithm:
    if "scan_algorithm" not in data:
        return "prefix_product"
    value = _string(data, "scan_algorithm", path, "model")
    match value:
        case "prefix_product":
            return "prefix_product"
        case "vector_recurrence":
            return "vector_recurrence"
        case "checkpointed_prefix_product":
            return "checkpointed_prefix_product"
        case unsupported:
            raise TrainingConfigError(
                path,
                "model.scan_algorithm",
                f"unsupported algorithm {unsupported}",
            )


def _dataset_config(data: dict[str, JsonValue], path: Path) -> DatasetConfig:
    _only_fields(
        data,
        path,
        "data",
        {
            "repository",
            "revision",
            "train_index_path",
            "train_shard_paths",
            "validation_index_path",
            "validation_shard_paths",
        },
    )
    return DatasetConfig(
        repository=_string(data, "repository", path, "data"),
        revision=_string(data, "revision", path, "data"),
        train_index_path=Path(_string(data, "train_index_path", path, "data")),
        train_shard_paths=_paths(data, "train_shard_paths", path, "data"),
        validation_index_path=Path(
            _string(data, "validation_index_path", path, "data")
        ),
        validation_shard_paths=_paths(data, "validation_shard_paths", path, "data"),
    )


def _tokenizer_config(data: dict[str, JsonValue], path: Path) -> TokenizerConfig:
    _only_fields(data, path, "tokenizer", {"repository", "revision"})
    return TokenizerConfig(
        repository=_string(data, "repository", path, "tokenizer"),
        revision=_string(data, "revision", path, "tokenizer"),
    )


def _optimization_config(
    data: dict[str, JsonValue], path: Path, context_length: int
) -> OptimizationConfig:
    expected = {
        "batch_size",
        "gradient_accumulation_steps",
        "max_input_tokens",
        "learning_rate",
        "weight_decay",
        "adam_beta1",
        "adam_beta2",
        "max_grad_norm",
        "validation_batches",
        "validation_interval_steps",
        "validation_interval_tokens",
        "progress_interval_steps",
        "warmup_input_tokens",
        "use_cosine_scheduler",
        "cosine_min_learning_rate",
        "use_bf16",
        "parameter_dtype",
        "compile_model",
        "regional_compile",
        "device",
        "seed",
    }
    _only_fields(data, path, "optimization", expected)
    device = _string(data, "device", path, "optimization")
    if device not in {"cpu", "cuda"}:
        raise TrainingConfigError(path, "optimization.device", "must be cpu or cuda")
    batch_size = _positive_integer(data, "batch_size", path, "optimization")
    gradient_accumulation_steps = _optional_positive_integer(
        data, "gradient_accumulation_steps", path, "optimization", 1
    )
    max_input_tokens = _positive_integer(data, "max_input_tokens", path, "optimization")
    validation_interval_steps = _positive_integer(
        data, "validation_interval_steps", path, "optimization"
    )
    tokens_per_optimizer_step = (
        batch_size * context_length * gradient_accumulation_steps
    )
    warmup_input_tokens = _optional_nonnegative_integer(
        data, "warmup_input_tokens", path, "optimization", 0
    )
    if warmup_input_tokens > max_input_tokens:
        raise TrainingConfigError(
            path,
            "optimization.warmup_input_tokens",
            "must not exceed max_input_tokens",
        )
    if warmup_input_tokens % tokens_per_optimizer_step != 0:
        raise TrainingConfigError(
            path,
            "optimization.warmup_input_tokens",
            "must align to complete optimizer windows",
        )
    use_cosine_scheduler = _boolean(data, "use_cosine_scheduler", path, "optimization")
    if use_cosine_scheduler and warmup_input_tokens >= max_input_tokens:
        raise TrainingConfigError(
            path,
            "optimization.warmup_input_tokens",
            "must be less than max_input_tokens when cosine scheduling is enabled",
        )
    compile_model = _boolean(data, "compile_model", path, "optimization")
    regional_compile = _regional_compile(data, path)
    if compile_model and regional_compile != "none":
        raise TrainingConfigError(
            path,
            "optimization.regional_compile",
            "must be none when compile_model is true",
        )
    return OptimizationConfig(
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_input_tokens=max_input_tokens,
        learning_rate=_positive_float(data, "learning_rate", path, "optimization"),
        weight_decay=_nonnegative_float(data, "weight_decay", path, "optimization"),
        adam_beta1=_optional_unit_interval_float(
            data, "adam_beta1", path, "optimization", 0.9
        ),
        adam_beta2=_optional_unit_interval_float(
            data, "adam_beta2", path, "optimization", 0.95
        ),
        max_grad_norm=_positive_float(data, "max_grad_norm", path, "optimization"),
        validation_batches=_positive_integer(
            data, "validation_batches", path, "optimization"
        ),
        validation_interval_steps=validation_interval_steps,
        validation_interval_tokens=_optional_positive_integer(
            data,
            "validation_interval_tokens",
            path,
            "optimization",
            validation_interval_steps * tokens_per_optimizer_step,
        ),
        progress_interval_steps=_optional_positive_integer(
            data,
            "progress_interval_steps",
            path,
            "optimization",
            validation_interval_steps,
        ),
        warmup_input_tokens=warmup_input_tokens,
        use_cosine_scheduler=use_cosine_scheduler,
        cosine_min_learning_rate=_nonnegative_float(
            data, "cosine_min_learning_rate", path, "optimization"
        ),
        use_bf16=_boolean(data, "use_bf16", path, "optimization"),
        parameter_dtype=_parameter_dtype(data, path),
        compile_model=compile_model,
        regional_compile=regional_compile,
        device=device,
        seed=_nonnegative_integer(data, "seed", path, "optimization"),
    )


def _parameter_dtype(
    data: dict[str, JsonValue], path: Path
) -> ParameterDtype:
    if "parameter_dtype" not in data:
        return "float32"
    value = _string(data, "parameter_dtype", path, "optimization")
    if value not in {"float32", "bfloat16"}:
        raise TrainingConfigError(
            path,
            "optimization.parameter_dtype",
            "must be float32 or bfloat16",
        )
    return "bfloat16" if value == "bfloat16" else "float32"


def _regional_compile(
    data: dict[str, JsonValue], path: Path
) -> RegionalCompileMode:
    if "regional_compile" not in data:
        return "none"
    value = _string(data, "regional_compile", path, "optimization")
    match value:
        case "none":
            return "none"
        case "nested_block":
            return "nested_block"
        case unsupported:
            raise TrainingConfigError(
                path,
                "optimization.regional_compile",
                f"unsupported mode {unsupported}",
            )


def _checkpoint_config(data: dict[str, JsonValue], path: Path) -> CheckpointConfig:
    _only_fields(data, path, "checkpoints", {"thresholds", "save_full_resume"})
    thresholds = _positive_integer_tuple(data, "thresholds", path, "checkpoints")
    if tuple(sorted(thresholds)) != thresholds or len(set(thresholds)) != len(
        thresholds
    ):
        raise TrainingConfigError(
            path, "checkpoints.thresholds", "must be strictly increasing"
        )
    return CheckpointConfig(
        thresholds=thresholds,
        save_full_resume=_boolean(data, "save_full_resume", path, "checkpoints"),
    )
