from dataclasses import dataclass
from enum import IntEnum, unique
from pathlib import Path
from typing import Final

MMAP_INDEX_MAGIC: Final = b"MMIDIDX\x00\x00"
MMAP_INDEX_VERSION: Final = 1


@unique
class MegatronDType(IntEnum):
    UINT8 = 1
    INT8 = 2
    INT16 = 3
    INT32 = 4
    INT64 = 5
    FLOAT32 = 6
    FLOAT64 = 7
    UINT16 = 8

    @property
    def item_size(self) -> int:
        return _DTYPE_LAYOUTS[self.value - 1].item_size

    @property
    def array_typecode(self) -> str:
        return _DTYPE_LAYOUTS[self.value - 1].array_typecode

    @property
    def represents_token_ids(self) -> bool:
        return _DTYPE_LAYOUTS[self.value - 1].represents_token_ids


@dataclass(frozen=True, slots=True)
class MegatronIndexError(ValueError):
    source: Path | str
    detail: str

    def __str__(self) -> str:
        return f"invalid Megatron index at {self.source}: {self.detail}"


@dataclass(frozen=True, slots=True)
class _DTypeLayout:
    item_size: int
    array_typecode: str
    represents_token_ids: bool


_DTYPE_LAYOUTS: Final = (
    _DTypeLayout(item_size=1, array_typecode="B", represents_token_ids=True),
    _DTypeLayout(item_size=1, array_typecode="b", represents_token_ids=True),
    _DTypeLayout(item_size=2, array_typecode="h", represents_token_ids=True),
    _DTypeLayout(item_size=4, array_typecode="i", represents_token_ids=True),
    _DTypeLayout(item_size=8, array_typecode="q", represents_token_ids=True),
    _DTypeLayout(item_size=4, array_typecode="f", represents_token_ids=False),
    _DTypeLayout(item_size=8, array_typecode="d", represents_token_ids=False),
    _DTypeLayout(item_size=2, array_typecode="H", represents_token_ids=True),
)
