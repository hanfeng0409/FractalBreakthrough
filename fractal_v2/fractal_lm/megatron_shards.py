from __future__ import annotations

import sys
from array import array
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from fractal_v2.fractal_lm.megatron_index_types import MegatronIndexError

if TYPE_CHECKING:
    from fractal_v2.fractal_lm.megatron_index import MegatronIndex


@dataclass(frozen=True, slots=True)
class MegatronLogicalReader:
    index: MegatronIndex
    shard_paths: tuple[Path, ...]
    vocab_size: int
    shard_end_offsets: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self.index._validate_metadata()
        if self.vocab_size <= 0:
            raise MegatronIndexError(
                "logical shard stream", "vocab size must be positive"
            )
        if not self.shard_paths:
            raise MegatronIndexError(
                "logical shard stream", "at least one bin shard is required"
            )

        normalized_paths = tuple(path.resolve() for path in self.shard_paths)
        ordered_paths = tuple(sorted(normalized_paths, key=Path.as_posix))
        if normalized_paths != ordered_paths:
            raise MegatronIndexError(
                "logical shard stream", "bin shards must be supplied in path order"
            )
        if len(set(normalized_paths)) != len(normalized_paths):
            raise MegatronIndexError(
                "logical shard stream", "bin shard paths must be unique"
            )

        cumulative_size = 0
        shard_end_offsets: list[int] = []
        for shard_path in normalized_paths:
            if shard_path.suffix != ".bin":
                raise MegatronIndexError(shard_path, "expected a .bin shard path")
            if not shard_path.is_file():
                raise MegatronIndexError(shard_path, "bin shard is not a regular file")
            shard_size = shard_path.stat().st_size
            if shard_size % self.index.dtype.item_size != 0:
                raise MegatronIndexError(
                    shard_path,
                    f"file size {shard_size} is not aligned to "
                    f"{self.index.dtype.item_size}-byte dtype",
                )
            cumulative_size += shard_size
            shard_end_offsets.append(cumulative_size)

        for sequence_number, (sequence_length, pointer) in enumerate(
            zip(self.index.sequence_lengths, self.index.sequence_pointers, strict=True)
        ):
            sequence_end = pointer + sequence_length * self.index.dtype.item_size
            if sequence_end > cumulative_size:
                raise MegatronIndexError(
                    self.index.path,
                    f"sequence {sequence_number} ends at {sequence_end}, beyond "
                    f"the {cumulative_size}-byte logical shard stream",
                )

        object.__setattr__(self, "shard_paths", normalized_paths)
        object.__setattr__(self, "shard_end_offsets", tuple(shard_end_offsets))

    def read_sequence(self, sequence_number: int) -> array:
        if sequence_number < 0 or sequence_number >= self.index.sequence_count:
            raise MegatronIndexError(
                self.index.path, f"sequence number {sequence_number} is out of range"
            )
        return self.read_window(
            byte_pointer=self.index.sequence_pointers[sequence_number],
            token_count=self.index.sequence_lengths[sequence_number],
        )

    def read_window(self, byte_pointer: int, token_count: int) -> array:
        if not self.index.dtype.represents_token_ids:
            raise MegatronIndexError(
                self.index.path,
                f"dtype {self.index.dtype.name} cannot represent token ids",
            )
        if byte_pointer < 0 or token_count < 0:
            raise MegatronIndexError(
                self.index.path, "window pointer and token count must be non-negative"
            )
        if byte_pointer % self.index.dtype.item_size != 0:
            raise MegatronIndexError(
                self.index.path,
                f"window pointer {byte_pointer} is not aligned to "
                f"{self.index.dtype.item_size}-byte dtype",
            )

        raw_values = self._read_logical_bytes(
            byte_pointer, token_count * self.index.dtype.item_size
        )
        values = array(self.index.dtype.array_typecode)
        values.frombytes(raw_values)
        if sys.byteorder != "little" and self.index.dtype.item_size > 1:
            values.byteswap()
        for token_id in values:
            if token_id < 0 or token_id >= self.vocab_size:
                raise MegatronIndexError(
                    self.index.path,
                    f"token id {token_id} is outside vocabulary size {self.vocab_size}",
                )
        return values

    def _read_logical_bytes(self, byte_pointer: int, byte_count: int) -> bytes:
        total_size = self.shard_end_offsets[-1]
        if byte_pointer + byte_count > total_size:
            raise MegatronIndexError(
                self.index.path,
                f"window ending at {byte_pointer + byte_count} exceeds "
                f"the {total_size}-byte logical shard stream",
            )

        remaining = byte_count
        current_pointer = byte_pointer
        shard_number = bisect_right(self.shard_end_offsets, current_pointer)
        chunks: list[bytes] = []
        while remaining > 0:
            shard_start = (
                0 if shard_number == 0 else self.shard_end_offsets[shard_number - 1]
            )
            shard_end = self.shard_end_offsets[shard_number]
            bytes_to_read = min(remaining, shard_end - current_pointer)
            shard_path = self.shard_paths[shard_number]
            with shard_path.open("rb") as shard_file:
                shard_file.seek(current_pointer - shard_start)
                chunk = _read_exact(shard_file, bytes_to_read, shard_path)
            chunks.append(chunk)
            remaining -= bytes_to_read
            current_pointer += bytes_to_read
            shard_number += 1
        return b"".join(chunks)


def _read_exact(shard_file: BinaryIO, byte_count: int, source: Path) -> bytes:
    data = shard_file.read(byte_count)
    if len(data) != byte_count:
        raise MegatronIndexError(
            source, f"expected {byte_count} bytes but reached end of file"
        )
    return data
