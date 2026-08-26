from __future__ import annotations

from dataclasses import dataclass

import torch

from fractal_v2.fractal_lm.megatron_index import MegatronLogicalReader
from fractal_v2.fractal_lm.sequential_pile_loader import (
    SequentialPileLoader,
    SequentialPileLoaderState,
    TokenBatch,
)


@dataclass(frozen=True, slots=True)
class RankStridedPileLoaderConfigurationError(ValueError):
    field_name: str
    value: int
    detail: str

    def __str__(self) -> str:
        return f"invalid {self.field_name}={self.value}: {self.detail}"


class RankStridedPileLoader(SequentialPileLoader):
    """Read one rank's disjoint sample positions from a shared sequential stream."""

    def __init__(
        self,
        reader: MegatronLogicalReader,
        *,
        batch_size: int,
        context_length: int = 2048,
        rank: int,
        world_size: int,
        state: SequentialPileLoaderState | None = None,
    ) -> None:
        if world_size <= 0:
            raise RankStridedPileLoaderConfigurationError(
                field_name="world_size",
                value=world_size,
                detail="must be positive",
            )
        if not 0 <= rank < world_size:
            raise RankStridedPileLoaderConfigurationError(
                field_name="rank",
                value=rank,
                detail=f"must be within 0..{world_size - 1}",
            )
        super().__init__(
            reader,
            batch_size=batch_size,
            context_length=context_length,
            state=state,
        )
        self._rank = rank
        self._world_size = world_size

    def next_batch(self) -> TokenBatch:
        input_rows: list[torch.Tensor] = []
        label_rows: list[torch.Tensor] = []
        global_batch_start = self.state

        for local_sample_index in range(self._batch_size):
            global_sample_index = self._rank + local_sample_index * self._world_size
            sample_start = self._advance(
                global_batch_start,
                global_sample_index * self._context_length,
            )
            raw_tensor = torch.tensor(
                self._read_full_sample(sample_start),
                dtype=torch.long,
            )
            input_rows.append(raw_tensor[:-1])
            label_rows.append(raw_tensor[1:])

        self._state = self._advance(
            global_batch_start,
            self._world_size * self._batch_size * self._context_length,
        )
        return TokenBatch(
            input_ids=torch.stack(input_rows),
            labels=torch.stack(label_rows),
            input_token_count=self._batch_size * self._context_length,
        )
