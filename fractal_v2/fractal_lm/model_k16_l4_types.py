from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, TypeAlias, assert_never

DEFAULT_VOCAB_SIZE: Final = 50_432
DEFAULT_CONTEXT_LENGTH: Final = 2_048
DEFAULT_D_MODEL: Final = 768
DEFAULT_LAYERS: Final = 12
DEFAULT_N_OPS: Final = 16
DEFAULT_LEVELS: Final = 4
Architecture: TypeAlias = Literal["ifs_orbit", "transformer_pp", "ifs_orbit_hybrid", "ifs_orbit_static_lib", "mamba_official"]
ChunkStateUpdate: TypeAlias = Literal["token_composed", "single"]
NormType: TypeAlias = Literal["layernorm", "rmsnorm"]
FFNType: TypeAlias = Literal["gelu", "swiglu"]
ScanMode: TypeAlias = Literal["dense", "block_diagonal_d_model"]
ScanAlgorithm: TypeAlias = Literal[
    "prefix_product", "vector_recurrence", "checkpointed_prefix_product"
]


@dataclass(frozen=True, slots=True)
class ModelK16L4ConfigError(ValueError):
    field_name: str
    value: int | str
    detail: str

    def __str__(self) -> str:
        return f"invalid {self.field_name}={self.value}: {self.detail}"


@dataclass(frozen=True, slots=True)
class ModelK16L4Config:
    vocab_size: int = DEFAULT_VOCAB_SIZE
    context_length: int = DEFAULT_CONTEXT_LENGTH
    d_model: int = DEFAULT_D_MODEL
    layers: int = DEFAULT_LAYERS
    n_ops: int = DEFAULT_N_OPS
    levels: int = DEFAULT_LEVELS
    scan_chunk_size: int = 64
    operator_group_size: int | None = None
    scan_mode: ScanMode = "dense"
    scan_heads: int = 1
    scan_algorithm: ScanAlgorithm = "prefix_product"
    tie_word_embeddings: bool = False
    architecture: Architecture = "ifs_orbit"
    state_feedback: bool = True
    chunk_state_update: ChunkStateUpdate = "token_composed"
    norm_type: NormType = "layernorm"
    ffn_type: FFNType = "gelu"
    direction_codebook_size: int = 0
    transformer_every: int = 0
    block_pattern: str = ""

    def __post_init__(self) -> None:
        match self.architecture:
            case "ifs_orbit" | "transformer_pp" | "ifs_orbit_hybrid" | "ifs_orbit_static_lib" | "mamba_official":
                pass
            case unreachable:
                assert_never(unreachable)
        match self.chunk_state_update:
            case "token_composed" | "single":
                pass
            case unreachable:
                assert_never(unreachable)
        match self.norm_type:
            case "layernorm" | "rmsnorm":
                pass
            case unreachable:
                assert_never(unreachable)
        match self.ffn_type:
            case "gelu" | "swiglu":
                pass
            case unreachable:
                assert_never(unreachable)
        if self.block_pattern:
            if self.architecture != "ifs_orbit_static_lib":
                raise ModelK16L4ConfigError(
                    "block_pattern", self.block_pattern,
                    "only supported for ifs_orbit_static_lib",
                )
            if self.transformer_every > 0:
                raise ModelK16L4ConfigError(
                    "block_pattern", self.block_pattern,
                    "mutually exclusive with transformer_every",
                )
            if any(ch not in "st" for ch in self.block_pattern):
                raise ModelK16L4ConfigError(
                    "block_pattern", self.block_pattern,
                    "must contain only 's' (static_lib) and 't' (transformer_pp)",
                )
            if self.layers % len(self.block_pattern) != 0:
                raise ModelK16L4ConfigError(
                    "block_pattern", self.block_pattern,
                    "layers must be divisible by len(block_pattern)",
                )
        if self.transformer_every < 0:
            raise ModelK16L4ConfigError(
                "transformer_every", self.transformer_every, "must be non-negative"
            )
        if self.transformer_every > 0 and self.architecture != "ifs_orbit_static_lib":
            raise ModelK16L4ConfigError(
                "transformer_every",
                self.transformer_every,
                "only supported for ifs_orbit_static_lib",
            )
        if self.direction_codebook_size < 0:
            raise ModelK16L4ConfigError(
                "direction_codebook_size",
                self.direction_codebook_size,
                "must be non-negative",
            )
        if (
            self.direction_codebook_size > 0
            and self.architecture == "ifs_orbit_hybrid"
            and self.chunk_state_update == "token_composed"
        ):
            raise ModelK16L4ConfigError(
                "direction_codebook_size",
                self.direction_codebook_size,
                "token_composed hybrid codebook is not supported",
            )
        if self.scan_chunk_size <= 0:
            raise ModelK16L4ConfigError(
                "scan_chunk_size", self.scan_chunk_size, "must be positive"
            )
        if self.scan_heads <= 0:
            raise ModelK16L4ConfigError(
                "scan_heads", self.scan_heads, "must be positive"
            )
        if self.operator_group_size is not None and (
            self.operator_group_size <= 0 or self.n_ops % self.operator_group_size != 0
        ):
            raise ModelK16L4ConfigError(
                "operator_group_size",
                self.operator_group_size,
                f"must be a positive divisor of n_ops={self.n_ops}",
            )
        match self.scan_mode:
            case "dense":
                if self.scan_heads != 1:
                    raise ModelK16L4ConfigError(
                        "scan_heads", self.scan_heads, "dense mode requires one head"
                    )
            case "block_diagonal_d_model":
                if self.d_model % self.scan_heads != 0:
                    raise ModelK16L4ConfigError(
                        "scan_heads",
                        self.scan_heads,
                        f"must divide d_model={self.d_model}",
                    )
            case unreachable:
                assert_never(unreachable)
        match self.scan_algorithm:
            case "prefix_product" | "vector_recurrence" | "checkpointed_prefix_product":
                pass
            case unreachable:
                assert_never(unreachable)


DEFAULT_CONFIG: Final = ModelK16L4Config()


def parameter_count(
    vocab_size: int,
    d_model: int,
    layers: int,
    n_ops: int = DEFAULT_N_OPS,
    levels: int = DEFAULT_LEVELS,
    tie_word_embeddings: bool = False,
    architecture: Architecture = "ifs_orbit",
    chunk_state_update: ChunkStateUpdate = "token_composed",
    norm_type: NormType = "layernorm",
    ffn_type: FFNType = "gelu",
    direction_codebook_size: int = 0,
    transformer_every: int = 0,
    block_pattern: str = "",
) -> int:
    if architecture == "mamba_official":
        # state-spaces/mamba reference block: d_inner = 2*d_model, d_state = 16,
        # d_conv = 4, dt_rank = ceil(d_model / 16), tied embeddings, no biases
        # except conv1d and dt_proj.
        d_inner = 2 * d_model
        dt_rank = (d_model + 15) // 16
        block = (
            6 * d_model * d_model  # in_proj (4d^2) + out_proj (2d^2)
            + 4 * d_inner + d_inner  # conv1d weight + bias
            + d_inner * (dt_rank + 2 * 16)  # x_proj
            + dt_rank * d_inner + d_inner  # dt_proj + bias
            + d_inner * 16  # A_log
            + d_inner  # D
            + d_model  # block RMSNorm
        )
        return vocab_size * d_model + layers * block + d_model
    if architecture == "ifs_orbit_static_lib":
        head_dim = 64
        if d_model % head_dim != 0:
            raise ValueError("ifs_orbit_static_lib requires d_model divisible by 64")
        heads = d_model // head_dim
        intermediate_size = int(8 * d_model / 3)
        addressing = levels * heads * n_ops
        static_block = (
            4 * d_model * d_model  # attention (bias-free qkvo)
            + d_model * d_model  # bias-free out
            + d_model * addressing  # bias-free level_addr
            + (2 * d_model if norm_type == "rmsnorm" else 4 * d_model)
            + (
                3 * d_model * intermediate_size
                if ffn_type == "swiglu"
                else 8 * d_model * d_model + 5 * d_model
            )
        )
        # TransformerPP block (RMSNorm + fused-qkv attention + bias-free SwiGLU)
        transformer_block = 4 * d_model * d_model + 3 * d_model * intermediate_size + 2 * d_model
        if block_pattern:
            n_transformer = layers // len(block_pattern) * block_pattern.count("t")
        else:
            n_transformer = layers // transformer_every if transformer_every > 0 else 0
        total = (
            vocab_size * d_model
            + (layers - n_transformer) * static_block
            + n_transformer * transformer_block
            + (d_model if norm_type == "rmsnorm" else 2 * d_model)
            + n_ops * heads * head_dim * head_dim  # the single global library
        )
        if not tie_word_embeddings:
            total += d_model * vocab_size
        return total
    if architecture == "transformer_pp":
        head_dim = 64
        if d_model % head_dim != 0:
            raise ValueError("transformer_pp requires d_model divisible by 64")
        intermediate_size = int(8 * d_model / 3)
        return (
            vocab_size * d_model
            + layers
            * (4 * d_model * d_model + 3 * d_model * intermediate_size + 2 * d_model)
            + d_model
        )
    hybrid_extra_per_block = 5 * d_model * d_model if architecture == "ifs_orbit_hybrid" else 0
    if direction_codebook_size < 0:
        raise ValueError("direction_codebook_size must be non-negative")
    if (
        direction_codebook_size > 0
        and architecture == "ifs_orbit_hybrid"
        and chunk_state_update == "token_composed"
    ):
        raise ValueError("token_composed hybrid codebook is not supported")
    if architecture == "ifs_orbit_hybrid" and chunk_state_update == "single":
        token_update_parameters = 3 * d_model * d_model + d_model * n_ops + 3 * d_model + n_ops
        single_update_parameters = 5 * d_model * d_model + d_model * n_ops + 4 * d_model + n_ops
        if direction_codebook_size > 0:
            # replace dir_v2 (d_model**2 + d_model) with w_sel2
            # (d_model * direction_codebook_size + direction_codebook_size)
            single_update_parameters += (
                -d_model * d_model
                - d_model
                + d_model * direction_codebook_size
                + direction_codebook_size
            )
        hybrid_extra_per_block += single_update_parameters - token_update_parameters
    mixer_parameters = (
        5 * d_model * d_model
        + n_ops * (levels + 3) * d_model
        + (levels + 6) * d_model
        + n_ops * (levels + 2)
        + levels
        + 1
    )
    block_parameters = mixer_parameters + 8 * d_model * d_model + (4 + 5) * d_model + hybrid_extra_per_block
    if architecture == "ifs_orbit_hybrid":
        if norm_type == "rmsnorm":
            block_parameters -= 2 * d_model
        if ffn_type == "swiglu":
            block_parameters -= 5 * d_model
    total = (
        vocab_size * d_model
        + layers * block_parameters
        + 2 * d_model
        + d_model * vocab_size
        + vocab_size
    )
    if architecture == "ifs_orbit_hybrid" and norm_type == "rmsnorm":
        total -= d_model
    if architecture == "ifs_orbit_hybrid" and direction_codebook_size > 0:
        total += direction_codebook_size * d_model
    if tie_word_embeddings:
        total -= d_model * vocab_size
    return total
