from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, TypedDict

from fractal_v2.training_config_parse import JsonValue

DEFAULT_TOKENIZER: Final = "EleutherAI/gpt-neox-20b"
DEFAULT_TOKENIZER_REVISION: Final = "c292233c833e336628618a88a648727eb3dff0a7"
DEFAULT_CONTEXT_LENGTH: Final = 2_048


@dataclass(frozen=True, slots=True)
class PileValidationConfigurationError(ValueError):
    field: str
    detail: str

    def __str__(self) -> str:
        return f"invalid validation conversion {self.field}: {self.detail}"


@dataclass(frozen=True, slots=True)
class PileValidationInputError(ValueError):
    source: Path
    line_number: int
    detail: str

    def __str__(self) -> str:
        return f"invalid Pile record {self.source}:{self.line_number}: {self.detail}"


@dataclass(frozen=True, slots=True)
class PileValidationTokenError(ValueError):
    document_number: int
    token_position: int
    token_id: int
    vocab_size: int

    def __str__(self) -> str:
        return (
            f"document {self.document_number} token {self.token_position} id "
            f"{self.token_id} is outside vocabulary size {self.vocab_size}"
        )


@dataclass(frozen=True, slots=True)
class PileValidationDependencyError(RuntimeError):
    dependency: str

    def __str__(self) -> str:
        return f"{self.dependency} is required for this validation input"


@dataclass(frozen=True, slots=True)
class ValidationOutputExistsError(FileExistsError):
    path: Path

    def __str__(self) -> str:
        return f"refusing to overwrite existing validation output {self.path}; pass --force"


class Tokenizer(Protocol):
    eod_token_id: int
    vocab_size: int

    def encode(self, text: str) -> tuple[int, ...]: ...


@dataclass(frozen=True, slots=True)
class ValidationConversionRequest:
    source_path: Path
    output_directory: Path
    tokenizer: Tokenizer
    tokenizer_repository: str = DEFAULT_TOKENIZER
    tokenizer_revision: str = DEFAULT_TOKENIZER_REVISION
    context_length: int = DEFAULT_CONTEXT_LENGTH
    max_documents: int | None = None
    max_tokens: int | None = None
    force: bool = False

    @property
    def sequence_length(self) -> int:
        return self.context_length + 1


@dataclass(frozen=True, slots=True)
class ValidationConversionSummary:
    index_path: Path
    shard_path: Path
    manifest_path: Path
    document_count: int
    source_token_count: int
    written_token_count: int
    dropped_tail_token_count: int


@dataclass(frozen=True, slots=True)
class PileDocument:
    text: str


@dataclass(frozen=True, slots=True)
class HuggingFaceTokenizer:
    eod_token_id: int
    vocab_size: int
    encoder: Callable[[str], list[int]]

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(self.encoder(text))


class DigestMetadata(TypedDict):
    path: str
    sha256: str
    size_bytes: int


class ValidationManifest(TypedDict):
    format: str
    source: dict[str, JsonValue]
    tokenizer: dict[str, JsonValue]
    packing: dict[str, JsonValue]
    output: dict[str, DigestMetadata]
