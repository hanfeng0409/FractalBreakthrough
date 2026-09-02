import struct
from pathlib import Path

import pytest

from fractal_v2.fractal_lm.megatron_index import MegatronIndex, MegatronLogicalReader
from fractal_v2.fractal_lm.sequential_pile_loader import (
    SequentialPileLoader,
    SequentialPileLoaderExhaustedError,
    SequentialPileLoaderState,
)


def make_reader(
    directory: Path, sequences: tuple[tuple[int, ...], ...]
) -> MegatronLogicalReader:
    sequence_lengths = tuple(len(sequence) for sequence in sequences)
    sequence_pointers: list[int] = []
    token_count = 0
    for sequence_length in sequence_lengths:
        sequence_pointers.append(token_count * 2)
        token_count += sequence_length

    index_path = directory / "document.idx"
    index_path.write_bytes(
        b"".join(
            (
                b"MMIDIDX\x00\x00",
                struct.pack("<Q", 1),
                struct.pack("<B", 8),
                struct.pack("<Q", len(sequence_lengths)),
                struct.pack("<Q", len(sequence_lengths)),
                struct.pack(f"<{len(sequence_lengths)}i", *sequence_lengths),
                struct.pack(f"<{len(sequence_pointers)}q", *sequence_pointers),
                struct.pack(
                    f"<{len(sequence_lengths)}q",
                    *range(len(sequence_lengths)),
                ),
            )
        )
    )
    shard_path = directory / "document-00000.bin"
    shard_path.write_bytes(
        struct.pack(
            f"<{token_count}H",
            *(token_id for sequence in sequences for token_id in sequence),
        )
    )
    return MegatronLogicalReader(
        index=MegatronIndex.from_path(index_path),
        shard_paths=(shard_path,),
        vocab_size=64,
    )


def test_loader_builds_causal_windows_across_indexed_sequence_boundaries(
    tmp_path: Path,
) -> None:
    # Given: indexed sequences whose two samples cross logical sequence boundaries
    reader = make_reader(tmp_path, ((1, 2), (3, 4, 5), (6, 7, 8, 9)))
    loader = SequentialPileLoader(reader, batch_size=2, context_length=3)

    # When: the next sequential batch is consumed
    batch = loader.next_batch()

    # Then: labels are one-token shifts and the next cursor advances by inputs only
    assert batch.input_ids.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert batch.labels.tolist() == [[2, 3, 4], [5, 6, 7]]
    assert loader.state == SequentialPileLoaderState(
        sequence_index=2,
        offset_within_sequence=1,
    )


def test_loader_reports_only_input_tokens_for_each_successful_batch(
    tmp_path: Path,
) -> None:
    # Given: enough logical tokens to form a two-sample batch
    reader = make_reader(tmp_path, ((1, 2, 3), (4, 5, 6, 7)))
    loader = SequentialPileLoader(reader, batch_size=2, context_length=2)

    # When: the batch is consumed
    batch = loader.next_batch()

    # Then: the shifted label tokens do not inflate the reported input token count
    assert batch.input_token_count == 4
    assert batch.input_ids.numel() == 4


def test_loader_resumes_from_serialized_cursor_without_changing_the_sequence(
    tmp_path: Path,
) -> None:
    # Given: a loader that has already consumed one batch from a logical token stream
    reader = make_reader(tmp_path, ((1, 2, 3), (4, 5), (6, 7, 8, 9, 10)))
    original_loader = SequentialPileLoader(reader, batch_size=2, context_length=2)
    original_loader.next_batch()
    saved_state = original_loader.state.to_dict()
    resumed_loader = SequentialPileLoader(
        reader,
        batch_size=2,
        context_length=2,
        state=SequentialPileLoaderState.from_dict(saved_state),
    )

    # When: both loaders consume their next batch
    expected_batch = original_loader.next_batch()
    resumed_batch = resumed_loader.next_batch()

    # Then: serialization preserves the exact next input/label windows and cursor
    assert resumed_batch.input_ids.tolist() == expected_batch.input_ids.tolist()
    assert resumed_batch.labels.tolist() == expected_batch.labels.tolist()
    assert resumed_loader.state == original_loader.state


def test_loader_raises_typed_exhaustion_without_advancing_for_an_incomplete_sample(
    tmp_path: Path,
) -> None:
    # Given: fewer than context_length + 1 logical tokens remain
    reader = make_reader(tmp_path, ((1, 2), (3,)))
    loader = SequentialPileLoader(reader, batch_size=1, context_length=3)

    # When: a full causal sample is requested
    with pytest.raises(SequentialPileLoaderExhaustedError) as error:
        loader.next_batch()

    # Then: the typed error reports the incomplete window and the cursor is unchanged
    assert error.value.required_token_count == 4
    assert error.value.available_token_count == 3
    assert loader.state == SequentialPileLoaderState(
        sequence_index=0,
        offset_within_sequence=0,
    )
