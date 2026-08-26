# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers>=4.51,<6", "zstandard>=0.23,<1"]
# ///
# How to run:
#   PYTHONPATH=. uv run --script fractal_v2/tools/prepare_validation.py --input /data/val.jsonl.zst --output-dir /data/validation

from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
from array import array
from collections.abc import Iterator
from io import TextIOWrapper
from pathlib import Path
from typing import Final

from fractal_v2.fractal_lm.megatron_index_types import (
    MMAP_INDEX_MAGIC,
    MMAP_INDEX_VERSION,
    MegatronDType,
)
from fractal_v2.tools.validation_conversion_output import (
    ManifestWriteRequest,
    digest,
    publish,
    write_manifest,
)
from fractal_v2.tools.validation_conversion_types import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_TOKENIZER,
    DEFAULT_TOKENIZER_REVISION,
    HuggingFaceTokenizer,
    PileDocument,
    PileValidationConfigurationError,
    PileValidationDependencyError,
    PileValidationInputError,
    PileValidationTokenError,
    Tokenizer,
    ValidationConversionRequest,
    ValidationConversionSummary,
    ValidationOutputExistsError,
)
from fractal_v2.training_config_parse import JsonValue

_HEADER: Final = struct.Struct("<9sQBQQ")
_INDEX_NAME: Final = "validation.idx"
_SHARD_NAME: Final = "validation-00000.bin"
_MANIFEST_NAME: Final = "validation.manifest.json"


def load_huggingface_tokenizer(
    repository: str, revision: str, local_path: Path | None = None
) -> Tokenizer:
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as error:
        raise PileValidationDependencyError("transformers") from error
    loaded = AutoTokenizer.from_pretrained(
        str(local_path) if local_path else repository,
        revision=revision,
        use_fast=True,
        local_files_only=True,
    )
    match loaded.eos_token_id:
        case int() as eod_token_id if not isinstance(eod_token_id, bool):
            pass
        case _:
            raise PileValidationConfigurationError(
                "tokenizer.eos_token_id", "must be a single integer"
            )

    def encode(text: str) -> list[int]:
        return loaded.encode(text, add_special_tokens=False)

    return HuggingFaceTokenizer(
        eod_token_id=eod_token_id,
        vocab_size=len(loaded),
        encoder=encode,
    )


def write_validation_dataset(
    request: ValidationConversionRequest,
) -> ValidationConversionSummary:
    _validate_request(request)
    source_path = request.source_path.resolve()
    output_directory = request.output_directory.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    final_paths = tuple(output_directory / name for name in (_INDEX_NAME, _SHARD_NAME, _MANIFEST_NAME))
    if not request.force:
        for output_path in final_paths:
            if output_path.exists():
                raise ValidationOutputExistsError(output_path)

    source_digest = digest(source_path)
    document_count = 0
    source_token_count = 0
    written_token_count = 0
    sequence_pointers: list[int] = []
    buffered_tokens = array(MegatronDType.UINT16.array_typecode)
    with tempfile.TemporaryDirectory(prefix=".prepare-validation-", dir=output_directory) as staging_name:
        staging_directory = Path(staging_name)
        staged_shard = staging_directory / _SHARD_NAME
        with staged_shard.open("xb") as shard_file:
            for line_number, line in enumerate(_read_jsonl(source_path), start=1):
                if request.max_documents is not None and document_count >= request.max_documents:
                    break
                document = _parse_document(line, source_path, line_number)
                tokens = request.tokenizer.encode(document.text) + (request.tokenizer.eod_token_id,)
                _validate_tokens(tokens, document_count + 1, request)
                if request.max_tokens is not None and source_token_count + len(tokens) > request.max_tokens:
                    break
                document_count += 1
                source_token_count += len(tokens)
                buffered_tokens.extend(tokens)
                while len(buffered_tokens) >= request.sequence_length:
                    sequence_pointers.append(written_token_count * MegatronDType.UINT16.item_size)
                    packed = buffered_tokens[: request.sequence_length]
                    if sys.byteorder != "little":
                        packed.byteswap()
                    packed.tofile(shard_file)
                    del buffered_tokens[: request.sequence_length]
                    written_token_count += request.sequence_length
        staged_index = staging_directory / _INDEX_NAME
        _write_index(staged_index, tuple(sequence_pointers), request.sequence_length)
        staged_manifest = staging_directory / _MANIFEST_NAME
        write_manifest(
            ManifestWriteRequest(
                staged_manifest,
                request,
                source_path,
                source_digest,
                document_count,
                source_token_count,
                written_token_count,
            ),
            staged_index,
            staged_shard,
        )
        publish(staging_directory, output_directory, request.force)
    return ValidationConversionSummary(
        index_path=output_directory / _INDEX_NAME,
        shard_path=output_directory / _SHARD_NAME,
        manifest_path=output_directory / _MANIFEST_NAME,
        document_count=document_count,
        source_token_count=source_token_count,
        written_token_count=written_token_count,
        dropped_tail_token_count=len(buffered_tokens),
    )


def _validate_request(request: ValidationConversionRequest) -> None:
    if request.context_length <= 0:
        raise PileValidationConfigurationError("context_length", "must be positive")
    if request.max_documents is not None and request.max_documents < 0:
        raise PileValidationConfigurationError("max_documents", "must be non-negative")
    if request.max_tokens is not None and request.max_tokens < 0:
        raise PileValidationConfigurationError("max_tokens", "must be non-negative")
    if not 1 <= request.tokenizer.vocab_size <= 65_536:
        raise PileValidationConfigurationError("tokenizer.vocab_size", "must fit uint16")
    _validate_tokens((request.tokenizer.eod_token_id,), 0, request)


def _parse_document(line: str, source: Path, line_number: int) -> PileDocument:
    try:
        value: JsonValue = json.loads(line)
    except json.JSONDecodeError as error:
        raise PileValidationInputError(source, line_number, "malformed JSON") from error
    match value:
        case {"text": str() as text}:
            return PileDocument(text)
        case {"text": _}:
            raise PileValidationInputError(source, line_number, "field text must be a string")
        case _:
            raise PileValidationInputError(source, line_number, "field text is required")


def _validate_tokens(
    tokens: tuple[int, ...], document_number: int, request: ValidationConversionRequest
) -> None:
    for token_position, token_id in enumerate(tokens):
        if isinstance(token_id, bool) or not 0 <= token_id < request.tokenizer.vocab_size:
            raise PileValidationTokenError(
                document_number, token_position, token_id, request.tokenizer.vocab_size
            )


def _read_jsonl(source_path: Path) -> Iterator[str]:
    if source_path.suffix != ".zst":
        with source_path.open(encoding="utf-8") as source_file:
            yield from source_file
        return
    try:
        import zstandard
    except ModuleNotFoundError as error:
        raise PileValidationDependencyError("zstandard") from error
    with (
        source_path.open("rb") as compressed_file,
        zstandard.ZstdDecompressor().stream_reader(compressed_file) as reader,
        TextIOWrapper(reader, encoding="utf-8") as source_file,
    ):
        yield from source_file


def _write_index(index_path: Path, pointers: tuple[int, ...], sequence_length: int) -> None:
    sequence_count = len(pointers)
    with index_path.open("xb") as index_file:
        index_file.write(
            _HEADER.pack(
                MMAP_INDEX_MAGIC,
                MMAP_INDEX_VERSION,
                MegatronDType.UINT16.value,
                sequence_count,
                sequence_count,
            )
        )
        index_file.write(struct.pack(f"<{sequence_count}i", *(sequence_length for _ in pointers)))
        index_file.write(struct.pack(f"<{sequence_count}q", *pointers))
        index_file.write(struct.pack(f"<{sequence_count}q", *range(sequence_count)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--tokenizer-revision", default=DEFAULT_TOKENIZER_REVISION)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--context-length", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    try:
        tokenizer = load_huggingface_tokenizer(
            arguments.tokenizer, arguments.tokenizer_revision, arguments.tokenizer_path
        )
        summary = write_validation_dataset(
            ValidationConversionRequest(
                source_path=arguments.input,
                output_directory=arguments.output_dir,
                tokenizer=tokenizer,
                tokenizer_repository=arguments.tokenizer,
                tokenizer_revision=arguments.tokenizer_revision,
                context_length=arguments.context_length,
                max_documents=arguments.max_documents,
                max_tokens=arguments.max_tokens,
                force=arguments.force,
            )
        )
    except (
        PileValidationConfigurationError,
        PileValidationDependencyError,
        PileValidationInputError,
        PileValidationTokenError,
        ValidationOutputExistsError,
    ) as error:
        parser.error(str(error))
    print(f"index={summary.index_path} shard={summary.shard_path} manifest={summary.manifest_path}")


if __name__ == "__main__":
    main()
