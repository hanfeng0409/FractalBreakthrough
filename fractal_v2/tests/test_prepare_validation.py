import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from fractal_v2.fractal_lm.megatron_index import MegatronIndex, MegatronLogicalReader
from fractal_v2.tools.prepare_validation import (
    PileValidationInputError,
    PileValidationTokenError,
    ValidationConversionRequest,
    write_validation_dataset,
)


@dataclass(frozen=True, slots=True)
class FakeTokenizer:
    eod_token_id: int = 15
    vocab_size: int = 16

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(ord(character) - ord("a") + 1 for character in text)


def write_jsonl(path: Path, texts: tuple[str, ...]) -> None:
    path.write_text(
        "".join(json.dumps({"text": text}) + "\n" for text in texts),
        encoding="utf-8",
    )


def test_converter_appends_eod_and_roundtrips_complete_sequences(tmp_path: Path) -> None:
    # Given: plain JSONL documents whose final EOD-terminated tokens are incomplete
    source_path = tmp_path / "val.jsonl"
    output_directory = tmp_path / "validation"
    write_jsonl(source_path, ("a", "b", "c"))

    # When: documents are packed into context-length-plus-one token sequences
    summary = write_validation_dataset(
        ValidationConversionRequest(
            source_path=source_path,
            output_directory=output_directory,
            tokenizer=FakeTokenizer(),
            context_length=3,
        )
    )
    index = MegatronIndex.from_path(summary.index_path)
    reader = MegatronLogicalReader(
        index=index,
        shard_paths=(summary.shard_path,),
        vocab_size=16,
    )

    # Then: EOD preserves document boundaries and only complete samples are retained
    assert reader.read_sequence(0).tolist() == [1, 15, 2, 15]
    assert index.sequence_lengths == (4,)
    assert index.sequence_pointers == (0,)
    assert index.document_indices == (0,)
    assert summary.document_count == 3
    assert summary.source_token_count == 6
    assert summary.written_token_count == 4
    assert summary.dropped_tail_token_count == 2
    manifest = json.loads(summary.manifest_path.read_text(encoding="utf-8"))
    assert manifest["packing"]["dropped_tail_token_count"] == 2
    assert manifest["source"]["sha256"] == hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest()
    assert manifest["output"]["index"]["sha256"] == hashlib.sha256(
        summary.index_path.read_bytes()
    ).hexdigest()


def test_converter_uses_2049_tokens_for_default_training_context(tmp_path: Path) -> None:
    # Given: one document with exactly 2048 tokenizer tokens before its EOD marker
    source_path = tmp_path / "val.jsonl"
    output_directory = tmp_path / "validation"
    write_jsonl(source_path, ("a" * 2048,))

    # When: the default context length is used
    summary = write_validation_dataset(
        ValidationConversionRequest(
            source_path=source_path,
            output_directory=output_directory,
            tokenizer=FakeTokenizer(),
        )
    )
    index = MegatronIndex.from_path(summary.index_path)

    # Then: the on-disk sample has the causal 2049-token length
    assert index.sequence_lengths == (2049,)
    assert summary.written_token_count == 2049
    assert summary.dropped_tail_token_count == 0


def test_converter_stops_before_exceeding_document_and_token_limits(
    tmp_path: Path,
) -> None:
    # Given: more documents than either bounded smoke-run limit permits
    source_path = tmp_path / "val.jsonl"
    output_directory = tmp_path / "validation"
    write_jsonl(source_path, ("a", "b", "c"))

    # When: a one-document, three-token conversion is requested
    summary = write_validation_dataset(
        ValidationConversionRequest(
            source_path=source_path,
            output_directory=output_directory,
            tokenizer=FakeTokenizer(),
            context_length=1,
            max_documents=2,
            max_tokens=3,
        )
    )

    # Then: no document is cut before its EOD and accounting stays within both bounds
    assert summary.document_count == 1
    assert summary.source_token_count == 2
    assert summary.source_token_count <= 3
    assert summary.written_token_count == 2


def test_converter_respects_the_maximum_document_limit(tmp_path: Path) -> None:
    # Given: two complete documents and a limit that permits only the first
    source_path = tmp_path / "val.jsonl"
    output_directory = tmp_path / "validation"
    write_jsonl(source_path, ("a", "b"))

    # When: conversion is bounded by the document count alone
    summary = write_validation_dataset(
        ValidationConversionRequest(
            source_path=source_path,
            output_directory=output_directory,
            tokenizer=FakeTokenizer(),
            context_length=1,
            max_documents=1,
        )
    )

    # Then: the emitted sequence contains only the first EOD-terminated document
    reader = MegatronLogicalReader(
        index=MegatronIndex.from_path(summary.index_path),
        shard_paths=(summary.shard_path,),
        vocab_size=16,
    )
    assert summary.document_count == 1
    assert reader.read_sequence(0).tolist() == [1, 15]


def test_converter_rejects_missing_text_and_out_of_vocabulary_tokens(
    tmp_path: Path,
) -> None:
    # Given: malformed Pile JSON and a valid record that tokenizes outside uint16 vocab bounds
    malformed_path = tmp_path / "malformed.jsonl"
    malformed_path.write_text('{"meta": {}}\n', encoding="utf-8")
    invalid_token_path = tmp_path / "invalid-token.jsonl"
    write_jsonl(invalid_token_path, ("z",))

    # When: each source is converted through the same boundary parser and tokenizer seam
    with pytest.raises(PileValidationInputError, match="text"):
        write_validation_dataset(
            ValidationConversionRequest(
                source_path=malformed_path,
                output_directory=tmp_path / "malformed-output",
                tokenizer=FakeTokenizer(),
            )
        )
    with pytest.raises(PileValidationTokenError, match="outside vocabulary"):
        write_validation_dataset(
            ValidationConversionRequest(
                source_path=invalid_token_path,
                output_directory=tmp_path / "invalid-token-output",
                tokenizer=FakeTokenizer(),
            )
        )

    # Then: neither invalid source publishes a validation index
    assert not (tmp_path / "malformed-output" / "validation.idx").exists()
    assert not (tmp_path / "invalid-token-output" / "validation.idx").exists()
