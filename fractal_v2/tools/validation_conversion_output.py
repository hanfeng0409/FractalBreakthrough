from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from fractal_v2.tools.validation_conversion_types import (
    DigestMetadata,
    ValidationConversionRequest,
    ValidationManifest,
    ValidationOutputExistsError,
)

CANONICAL_SOURCE_REPOSITORY: Final = "mit-han-lab/pile-val-backup"
CANONICAL_SOURCE_FILE: Final = "val.jsonl.zst"
CANONICAL_SOURCE_SIZE_BYTES: Final = 470_907_480
CANONICAL_SOURCE_SHA256: Final = (
    "264c875d8bbd355d8daa9d032b75fd8fb91606218bb84dd1155b203fcd5fab92"
)


@dataclass(frozen=True, slots=True)
class ManifestWriteRequest:
    manifest_path: Path
    conversion: ValidationConversionRequest
    source_path: Path
    source_digest: DigestMetadata
    document_count: int
    source_token_count: int
    written_token_count: int


def digest(path: Path) -> DigestMetadata:
    hasher = hashlib.sha256()
    with path.open("rb") as source_file:
        while chunk := source_file.read(1 << 20):
            hasher.update(chunk)
    return {"path": path.name, "sha256": hasher.hexdigest(), "size_bytes": path.stat().st_size}


def write_manifest(
    request: ManifestWriteRequest, index_path: Path, shard_path: Path
) -> None:
    manifest: ValidationManifest = {
        "format": "fractal_v2.pile_validation.v1",
        "source": {
            **request.source_digest,
            "path": str(request.source_path),
            "repository": CANONICAL_SOURCE_REPOSITORY,
            "canonical_file": CANONICAL_SOURCE_FILE,
            "canonical_size_bytes": CANONICAL_SOURCE_SIZE_BYTES,
            "canonical_sha256": CANONICAL_SOURCE_SHA256,
        },
        "tokenizer": {
            "repository": request.conversion.tokenizer_repository,
            "revision": request.conversion.tokenizer_revision,
            "vocab_size": request.conversion.tokenizer.vocab_size,
            "eod_token_id": request.conversion.tokenizer.eod_token_id,
        },
        "packing": {
            "context_length": request.conversion.context_length,
            "sequence_length": request.conversion.sequence_length,
            "max_documents": request.conversion.max_documents,
            "max_tokens": request.conversion.max_tokens,
            "document_count": request.document_count,
            "source_token_count": request.source_token_count,
            "written_token_count": request.written_token_count,
            "dropped_tail_token_count": request.source_token_count
            - request.written_token_count,
        },
        "output": {"index": digest(index_path), "shard": digest(shard_path)},
    }
    with request.manifest_path.open("x", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2, sort_keys=True)
        manifest_file.write("\n")


def publish(staging_directory: Path, output_directory: Path, force: bool) -> None:
    for name in ("validation-00000.bin", "validation.idx", "validation.manifest.json"):
        destination = output_directory / name
        if destination.exists() and not force:
            raise ValidationOutputExistsError(destination)
        (staging_directory / name).replace(destination)
