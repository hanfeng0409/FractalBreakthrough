from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

import torch

from fractal_v2.fractal_lm.megatron_index import MegatronLogicalReader


class SequentialPileLoaderStateData(TypedDict):
    sequence_index: int
    offset_within_sequence: int


@dataclass(frozen=True, slots=True)
class SequentialPileLoaderState:
    sequence_index: int
    offset_within_sequence: int

    def __post_init__(self) -> None:
        if self.sequence_index < 0:
            raise SequentialPileLoaderConfigurationError(
                field_name="sequence_index",
                value=self.sequence_index,
                detail="must be non-negative",
            )
        if self.offset_within_sequence < 0:
            raise SequentialPileLoaderConfigurationError(
                field_name="offset_within_sequence",
                value=self.offset_within_sequence,
                detail="must be non-negative",
            )

    def to_dict(self) -> SequentialPileLoaderStateData:
        return {
            "sequence_index": self.sequence_index,
            "offset_within_sequence": self.offset_within_sequence,
        }

    @classmethod
    def from_dict(
        cls, data: SequentialPileLoaderStateData
    ) -> SequentialPileLoaderState:
        return cls(
            sequence_index=data["sequence_index"],
            offset_within_sequence=data["offset_within_sequence"],
        )


@dataclass(frozen=True, slots=True)
class TokenBatch:
    """Causal-LM tensors whose input count excludes the shifted label tokens."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    input_token_count: int


@dataclass(frozen=True, slots=True)
class SequentialPileLoaderConfigurationError(ValueError):
    field_name: str
    value: int
    detail: str

    def __str__(self) -> str:
        return f"invalid {self.field_name}={self.value}: {self.detail}"


@dataclass(frozen=True, slots=True)
class SequentialPileLoaderExhaustedError(RuntimeError):
    cursor: SequentialPileLoaderState
    required_token_count: int
    available_token_count: int

    def __str__(self) -> str:
        return (
            "sequential Pile stream cannot provide a full causal sample at "
            f"{self.cursor}: required {self.required_token_count} tokens, "
            f"available {self.available_token_count}"
        )


class SequentialPileLoader:
    def __init__(
        self,
        reader: MegatronLogicalReader,
        *,
        batch_size: int,
        context_length: int = 2048,
        state: SequentialPileLoaderState | None = None,
    ) -> None:
        if batch_size <= 0:
            raise SequentialPileLoaderConfigurationError(
                field_name="batch_size",
                value=batch_size,
                detail="must be positive",
            )
        if context_length <= 0:
            raise SequentialPileLoaderConfigurationError(
                field_name="context_length",
                value=context_length,
                detail="must be positive",
            )

        self._reader = reader
        self._batch_size = batch_size
        self._context_length = context_length
        initial_state = state or SequentialPileLoaderState(0, 0)
        self._state = self._validate_and_normalize_state(initial_state)

    @property
    def state(self) -> SequentialPileLoaderState:
        return self._state

    def next_batch(self) -> TokenBatch:
        input_rows: list[torch.Tensor] = []
        label_rows: list[torch.Tensor] = []
        next_state = self._state

        for _ in range(self._batch_size):
            raw_tokens = self._read_full_sample(next_state)
            raw_tensor = torch.tensor(raw_tokens, dtype=torch.long)
            input_rows.append(raw_tensor[:-1])
            label_rows.append(raw_tensor[1:])
            next_state = self._advance(next_state, self._context_length)

        batch = TokenBatch(
            input_ids=torch.stack(input_rows),
            labels=torch.stack(label_rows),
            input_token_count=self._batch_size * self._context_length,
        )
        self._state = next_state
        return batch

    def _read_full_sample(self, start: SequentialPileLoaderState) -> list[int]:
        required_token_count = self._context_length + 1
        token_ids: list[int] = []
        current = self._validate_and_normalize_state(start)

        while len(token_ids) < required_token_count:
            if current.sequence_index == self._reader.index.sequence_count:
                raise SequentialPileLoaderExhaustedError(
                    cursor=start,
                    required_token_count=required_token_count,
                    available_token_count=len(token_ids),
                )

            sequence_index = current.sequence_index
            sequence_length = self._reader.index.sequence_lengths[sequence_index]
            token_count = min(
                required_token_count - len(token_ids),
                sequence_length - current.offset_within_sequence,
            )
            byte_pointer = (
                self._reader.index.sequence_pointers[sequence_index]
                + current.offset_within_sequence * self._reader.index.dtype.item_size
            )
            token_ids.extend(
                self._reader.read_window(
                    byte_pointer=byte_pointer,
                    token_count=token_count,
                )
            )
            current = self._normalize_state(
                SequentialPileLoaderState(
                    sequence_index=sequence_index,
                    offset_within_sequence=current.offset_within_sequence + token_count,
                )
            )

        return token_ids

    def _advance(
        self, start: SequentialPileLoaderState, token_count: int
    ) -> SequentialPileLoaderState:
        current = self._validate_and_normalize_state(start)
        remaining = token_count

        while remaining > 0:
            sequence_index = current.sequence_index
            sequence_length = self._reader.index.sequence_lengths[sequence_index]
            consumed_token_count = min(
                remaining,
                sequence_length - current.offset_within_sequence,
            )
            remaining -= consumed_token_count
            current = self._normalize_state(
                SequentialPileLoaderState(
                    sequence_index=sequence_index,
                    offset_within_sequence=current.offset_within_sequence
                    + consumed_token_count,
                )
            )

        return current

    def _validate_and_normalize_state(
        self, state: SequentialPileLoaderState
    ) -> SequentialPileLoaderState:
        sequence_count = self._reader.index.sequence_count
        if state.sequence_index > sequence_count:
            raise SequentialPileLoaderConfigurationError(
                field_name="sequence_index",
                value=state.sequence_index,
                detail=f"must not exceed sequence count {sequence_count}",
            )
        if state.sequence_index == sequence_count:
            if state.offset_within_sequence != 0:
                raise SequentialPileLoaderConfigurationError(
                    field_name="offset_within_sequence",
                    value=state.offset_within_sequence,
                    detail="must be zero at the end of the stream",
                )
            return state

        sequence_length = self._reader.index.sequence_lengths[state.sequence_index]
        if state.offset_within_sequence > sequence_length:
            raise SequentialPileLoaderConfigurationError(
                field_name="offset_within_sequence",
                value=state.offset_within_sequence,
                detail=(
                    f"must not exceed length {sequence_length} of sequence "
                    f"{state.sequence_index}"
                ),
            )
        return self._normalize_state(state)

    def _normalize_state(
        self, state: SequentialPileLoaderState
    ) -> SequentialPileLoaderState:
        sequence_index = state.sequence_index
        sequence_count = self._reader.index.sequence_count
        while sequence_index < sequence_count:
            sequence_length = self._reader.index.sequence_lengths[sequence_index]
            if state.offset_within_sequence < sequence_length:
                return SequentialPileLoaderState(
                    sequence_index=sequence_index,
                    offset_within_sequence=state.offset_within_sequence,
                )
            sequence_index += 1
            state = SequentialPileLoaderState(
                sequence_index=sequence_index,
                offset_within_sequence=0,
            )
        return state
