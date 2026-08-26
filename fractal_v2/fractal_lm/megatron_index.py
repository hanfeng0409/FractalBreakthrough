from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Final, Self

from fractal_v2.fractal_lm.megatron_index_types import (
    MMAP_INDEX_MAGIC,
    MMAP_INDEX_VERSION,
    MegatronDType,
    MegatronIndexError,
)
from fractal_v2.fractal_lm.megatron_shards import (
    MegatronLogicalReader as _MegatronLogicalReader,
)

_HEADER: Final = struct.Struct("<9sQBQQ")


@dataclass(frozen=True, slots=True)
class MegatronIndex:
    path: Path
    version: int
    dtype: MegatronDType
    sequence_lengths: tuple[int, ...]
    sequence_pointers: tuple[int, ...]
    document_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        self._validate_metadata()

    @property
    def sequence_count(self) -> int:
        return len(self.sequence_lengths)

    @property
    def document_count(self) -> int:
        return len(self.document_indices)

    @classmethod
    def from_path(cls, index_path: Path) -> Self:
        resolved_path = index_path.resolve()
        with resolved_path.open("rb") as index_file:
            header = _read_exact(index_file, _HEADER.size, resolved_path)
            magic, version, dtype_code, sequence_count, document_count = _HEADER.unpack(
                header
            )
            if magic != MMAP_INDEX_MAGIC:
                raise MegatronIndexError(resolved_path, "expected MMIDIDX magic header")
            if version != MMAP_INDEX_VERSION:
                raise MegatronIndexError(
                    resolved_path,
                    f"expected version {MMAP_INDEX_VERSION}, got {version}",
                )
            try:
                dtype = MegatronDType(dtype_code)
            except ValueError as error:
                raise MegatronIndexError(
                    resolved_path, f"unsupported dtype code {dtype_code}"
                ) from error

            expected_size = _HEADER.size + sequence_count * 12 + document_count * 8
            actual_size = resolved_path.stat().st_size
            if actual_size != expected_size:
                raise MegatronIndexError(
                    resolved_path,
                    f"expected {expected_size} bytes from index counts, got {actual_size}",
                )

            sequence_lengths = _read_int_array(
                index_file, sequence_count, 4, "i", resolved_path
            )
            sequence_pointers = _read_int_array(
                index_file, sequence_count, 8, "q", resolved_path
            )
            document_indices = _read_int_array(
                index_file, document_count, 8, "q", resolved_path
            )

        return cls(
            path=resolved_path,
            version=version,
            dtype=dtype,
            sequence_lengths=sequence_lengths,
            sequence_pointers=sequence_pointers,
            document_indices=document_indices,
        )

    def _validate_metadata(self) -> None:
        if self.version != MMAP_INDEX_VERSION:
            raise MegatronIndexError(
                self.path,
                f"expected version {MMAP_INDEX_VERSION}, got {self.version}",
            )
        if len(self.sequence_lengths) != len(self.sequence_pointers):
            raise MegatronIndexError(
                self.path, "sequence length and pointer counts differ"
            )

        previous_pointer = 0
        for sequence_number, (sequence_length, pointer) in enumerate(
            zip(self.sequence_lengths, self.sequence_pointers, strict=True)
        ):
            if sequence_length < 0:
                raise MegatronIndexError(
                    self.path,
                    f"sequence {sequence_number} has negative length {sequence_length}",
                )
            if pointer < 0:
                raise MegatronIndexError(
                    self.path,
                    f"sequence {sequence_number} has negative pointer {pointer}",
                )
            if pointer % self.dtype.item_size != 0:
                raise MegatronIndexError(
                    self.path,
                    f"sequence {sequence_number} pointer {pointer} is not aligned to "
                    f"{self.dtype.item_size}-byte dtype",
                )
            if sequence_number > 0 and pointer < previous_pointer:
                raise MegatronIndexError(
                    self.path,
                    f"sequence {sequence_number} pointer {pointer} precedes "
                    f"the prior pointer {previous_pointer}",
                )
            previous_pointer = pointer


MegatronLogicalReader = _MegatronLogicalReader


def _read_exact(index_file: BinaryIO, byte_count: int, source: Path) -> bytes:
    data = index_file.read(byte_count)
    if len(data) != byte_count:
        raise MegatronIndexError(
            source, f"expected {byte_count} bytes but reached end of file"
        )
    return data


def _read_int_array(
    index_file: BinaryIO,
    count: int,
    item_size: int,
    format_code: str,
    source: Path,
) -> tuple[int, ...]:
    raw_values = _read_exact(index_file, count * item_size, source)
    return tuple(struct.unpack(f"<{count}{format_code}", raw_values))
