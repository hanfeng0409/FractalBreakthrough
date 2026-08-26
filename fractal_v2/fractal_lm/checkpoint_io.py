from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeVar

import torch

_TOKEN_COUNT_WIDTH: Final = 12

PayloadT = TypeVar("PayloadT")


@dataclass(frozen=True, slots=True)
class CheckpointAlreadyExistsError(FileExistsError):
    path: Path

    def __str__(self) -> str:
        return f"refusing to overwrite checkpoint: {self.path}"


def checkpoint_path(directory: Path, checkpoint_kind: str, target_tokens: int) -> Path:
    return (
        directory
        / f"{checkpoint_kind}_tokens_{target_tokens:0{_TOKEN_COUNT_WIDTH}d}.pt"
    )


def require_paths_absent(paths: Sequence[Path]) -> None:
    for path in paths:
        if path.exists():
            raise CheckpointAlreadyExistsError(path=path)


def write_new_checkpoint(path: Path, payload: PayloadT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as checkpoint_file:
            torch.save(payload, checkpoint_file)
    except FileExistsError as error:
        raise CheckpointAlreadyExistsError(path=path) from error
