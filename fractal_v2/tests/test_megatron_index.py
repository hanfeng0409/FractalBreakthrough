import struct
from dataclasses import dataclass
from pathlib import Path

import pytest

from fractal_v2.fractal_lm.megatron_index import (
    MegatronDType,
    MegatronIndex,
    MegatronIndexError,
    MegatronLogicalReader,
)


@dataclass(frozen=True, slots=True)
class IndexFixture:
    magic: bytes = b"MMIDIDX\x00\x00"
    version: int = 1
    dtype_code: int = 8
    sequence_lengths: tuple[int, ...] = (3, 2)
    sequence_pointers: tuple[int, ...] = (0, 6)
    document_indices: tuple[int, ...] = (0, 2)

    def to_bytes(self) -> bytes:
        return b"".join(
            (
                self.magic,
                struct.pack("<Q", self.version),
                struct.pack("<B", self.dtype_code),
                struct.pack("<Q", len(self.sequence_lengths)),
                struct.pack("<Q", len(self.document_indices)),
                struct.pack(f"<{len(self.sequence_lengths)}i", *self.sequence_lengths),
                struct.pack(
                    f"<{len(self.sequence_pointers)}q", *self.sequence_pointers
                ),
                struct.pack(f"<{len(self.document_indices)}q", *self.document_indices),
            )
        )


def write_index(directory: Path, fixture: IndexFixture) -> Path:
    index_path = directory / "document.idx"
    index_path.write_bytes(fixture.to_bytes())
    return index_path


def pack_uint16(*token_ids: int) -> bytes:
    return struct.pack(f"<{len(token_ids)}H", *token_ids)


def test_index_parses_metadata_and_reads_a_sequence_across_shards(
    tmp_path: Path,
) -> None:
    # Given: a uint16 index whose first sequence crosses two ordered bin shards
    index_path = write_index(tmp_path, IndexFixture())
    first_shard = tmp_path / "document-00000.bin"
    second_shard = tmp_path / "document-00001.bin"
    first_shard.write_bytes(pack_uint16(1, 2))
    second_shard.write_bytes(pack_uint16(3, 4, 5))

    # When: metadata and bounded sequence/window reads are requested
    index = MegatronIndex.from_path(index_path)
    reader = MegatronLogicalReader(
        index=index,
        shard_paths=(first_shard, second_shard),
        vocab_size=8,
    )

    # Then: global byte pointers address the concatenated logical byte stream
    assert index.dtype is MegatronDType.UINT16
    assert index.sequence_count == 2
    assert index.document_count == 2
    assert index.sequence_lengths == (3, 2)
    assert index.sequence_pointers == (0, 6)
    assert index.document_indices == (0, 2)
    assert reader.read_sequence(0).tolist() == [1, 2, 3]
    assert reader.read_sequence(1).tolist() == [4, 5]
    assert reader.read_window(byte_pointer=2, token_count=3).tolist() == [2, 3, 4]


def test_index_rejects_an_invalid_magic_header(tmp_path: Path) -> None:
    # Given: an index with a non-MMIDIDX magic header
    index_path = write_index(tmp_path, IndexFixture(magic=b"BADMAGIC!"))

    # When: the metadata parser reads the file
    # Then: it rejects the incompatible format
    with pytest.raises(MegatronIndexError):
        MegatronIndex.from_path(index_path)


def test_index_rejects_an_unsupported_version(tmp_path: Path) -> None:
    # Given: an otherwise valid index with a non-v1 version field
    index_path = write_index(tmp_path, IndexFixture(version=2))

    # When: the metadata parser reads the file
    # Then: it rejects the unsupported version
    with pytest.raises(MegatronIndexError):
        MegatronIndex.from_path(index_path)


def test_index_rejects_an_unknown_dtype_code(tmp_path: Path) -> None:
    # Given: an otherwise valid index with an unknown dtype code
    index_path = write_index(tmp_path, IndexFixture(dtype_code=99))

    # When: the metadata parser reads the file
    # Then: it rejects the unrepresentable dtype
    with pytest.raises(MegatronIndexError):
        MegatronIndex.from_path(index_path)


def test_index_rejects_a_pointer_not_aligned_to_its_dtype(tmp_path: Path) -> None:
    # Given: a uint16 sequence pointer that starts between token boundaries
    index_path = write_index(
        tmp_path,
        IndexFixture(
            sequence_lengths=(1,),
            sequence_pointers=(1,),
            document_indices=(0,),
        ),
    )

    # When: the metadata parser validates the physical offsets
    # Then: it rejects the malformed pointer before a reader can use it
    with pytest.raises(MegatronIndexError):
        MegatronIndex.from_path(index_path)


def test_reader_rejects_token_ids_outside_the_supplied_vocabulary(
    tmp_path: Path,
) -> None:
    # Given: a valid uint16 sequence containing a token equal to the vocab size
    index_path = write_index(
        tmp_path,
        IndexFixture(
            sequence_lengths=(2,),
            sequence_pointers=(0,),
            document_indices=(0,),
        ),
    )
    shard_path = tmp_path / "document-00000.bin"
    shard_path.write_bytes(pack_uint16(1, 8))
    reader = MegatronLogicalReader(
        index=MegatronIndex.from_path(index_path),
        shard_paths=(shard_path,),
        vocab_size=8,
    )

    # When: the reader decodes the requested sequence
    # Then: it rejects the invalid token id instead of returning it to the model
    with pytest.raises(MegatronIndexError):
        reader.read_sequence(0)
