# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run:
#   PYTHONPATH=. .venv/bin/python fractal_v2/tools/make_synthetic_indexed_dataset.py --output-dir /tmp/fractal-v2-data

from __future__ import annotations

import argparse
import struct
import sys
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from fractal_v2.fractal_lm.megatron_index_types import (
    MMAP_INDEX_MAGIC,
    MMAP_INDEX_VERSION,
)

_UINT16_DTYPE_CODE: Final = 8


@dataclass(frozen=True, slots=True)
class SyntheticDatasetConfigurationError(ValueError):
    field: str
    detail: str

    def __str__(self) -> str:
        return f"invalid synthetic dataset {self.field}: {self.detail}"


@dataclass(frozen=True, slots=True)
class SyntheticDatasetRequest:
    output_directory: Path
    vocab_size: int = 64
    train_token_count: int = 16_384
    validation_token_count: int = 4_096

    def __post_init__(self) -> None:
        for field, value in (
            ("vocab_size", self.vocab_size),
            ("train_token_count", self.train_token_count),
            ("validation_token_count", self.validation_token_count),
        ):
            if value < 2:
                raise SyntheticDatasetConfigurationError(field, "must be at least two")
        if self.vocab_size > 65_536:
            raise SyntheticDatasetConfigurationError(
                "vocab_size", "must fit uint16 token ids"
            )


@dataclass(frozen=True, slots=True)
class SyntheticDatasetPaths:
    train_index_path: Path
    train_shard_path: Path
    validation_index_path: Path
    validation_shard_path: Path


@dataclass(frozen=True, slots=True)
class _SplitRequest:
    directory: Path
    prefix: str
    token_count: int
    vocab_size: int


def write_synthetic_indexed_dataset(
    request: SyntheticDatasetRequest,
) -> SyntheticDatasetPaths:
    """Write deterministic, single-sequence MMIDIDX v1 uint16 train and validation splits."""
    request.output_directory.mkdir(parents=True, exist_ok=True)
    train_index_path, train_shard_path = _write_split(
        _SplitRequest(
            request.output_directory,
            "train",
            request.train_token_count,
            request.vocab_size,
        )
    )
    validation_index_path, validation_shard_path = _write_split(
        _SplitRequest(
            request.output_directory,
            "validation",
            request.validation_token_count,
            request.vocab_size,
        )
    )
    return SyntheticDatasetPaths(
        train_index_path=train_index_path,
        train_shard_path=train_shard_path,
        validation_index_path=validation_index_path,
        validation_shard_path=validation_shard_path,
    )


def _write_split(request: _SplitRequest) -> tuple[Path, Path]:
    index_path = request.directory / f"{request.prefix}.idx"
    shard_path = request.directory / f"{request.prefix}-00000.bin"
    token_ids = array(
        "H",
        (
            ((position * 17 + 11) % (request.vocab_size - 1)) + 1
            for position in range(request.token_count)
        ),
    )
    if sys.byteorder != "little":
        token_ids.byteswap()
    with shard_path.open("xb") as shard_file:
        token_ids.tofile(shard_file)
    with index_path.open("xb") as index_file:
        index_file.write(
            b"".join(
                (
                    struct.pack(
                        "<9sQBQQ",
                        MMAP_INDEX_MAGIC,
                        MMAP_INDEX_VERSION,
                        _UINT16_DTYPE_CODE,
                        1,
                        1,
                    ),
                    struct.pack("<i", request.token_count),
                    struct.pack("<q", 0),
                    struct.pack("<q", 0),
                )
            )
        )
    return index_path, shard_path


def main() -> None:
    """Create a local deterministic fixture with no network access."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--vocab-size", type=int, default=64)
    parser.add_argument("--train-token-count", type=int, default=16_384)
    parser.add_argument("--validation-token-count", type=int, default=4_096)
    args = parser.parse_args()
    paths = write_synthetic_indexed_dataset(
        SyntheticDatasetRequest(
            output_directory=args.output_dir,
            vocab_size=args.vocab_size,
            train_token_count=args.train_token_count,
            validation_token_count=args.validation_token_count,
        )
    )
    print(f"train={paths.train_index_path} validation={paths.validation_index_path}")


if __name__ == "__main__":
    main()
