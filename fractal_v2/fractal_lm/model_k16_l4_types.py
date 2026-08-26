from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

from typing_extensions import assert_never

DEFAULT_VOCAB_SIZE: Final = 50_432
DEFAULT_CONTEXT_LENGTH: Final = 2_048
DEFAULT_D_MODEL: Final = 768
DEFAULT_LAYERS: Final = 12
DEFAULT_N_OPS: Final = 16
DEFAULT_LEVELS: Final = 4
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

    def __post_init__(self) -> None:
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
) -> int:
    mixer_parameters = (
        5 * d_model * d_model
        + n_ops * (levels + 3) * d_model
        + (levels + 6) * d_model
        + n_ops * (levels + 2)
        + levels
        + 1
    )
    block_parameters = mixer_parameters + 8 * d_model * d_model + (4 + 5) * d_model
    return (
        vocab_size * d_model
        + layers * block_parameters
        + 2 * d_model
        + d_model * vocab_size
        + vocab_size
    )
