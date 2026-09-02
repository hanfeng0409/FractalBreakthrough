from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

JsonValue: TypeAlias = (
    str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
)


@dataclass(frozen=True, slots=True)
class TrainingConfigError(ValueError):
    path: Path
    field: str
    detail: str

    def __str__(self) -> str:
        return f"invalid training config {self.path} field {self.field}: {self.detail}"


def _mapping(value: JsonValue, path: Path, field: str) -> dict[str, JsonValue]:
    match value:
        case dict() as mapping:
            return mapping
        case _:
            raise TrainingConfigError(path, field, "must be a JSON object")


def _required(data: dict[str, JsonValue], name: str, path: Path) -> JsonValue:
    if name not in data:
        raise TrainingConfigError(path, name, "is required")
    return data[name]


def _string(data: dict[str, JsonValue], name: str, path: Path, section: str) -> str:
    value = _required(data, name, path)
    match value:
        case str() as text if text:
            return text
        case _:
            raise TrainingConfigError(
                path, f"{section}.{name}", "must be a non-empty string"
            )


def _boolean(data: dict[str, JsonValue], name: str, path: Path, section: str) -> bool:
    value = _required(data, name, path)
    match value:
        case bool() as enabled:
            return enabled
        case _:
            raise TrainingConfigError(path, f"{section}.{name}", "must be a boolean")


def _positive_integer(
    data: dict[str, JsonValue], name: str, path: Path, section: str
) -> int:
    value = _integer(_required(data, name, path), path, f"{section}.{name}")
    if value <= 0:
        raise TrainingConfigError(path, f"{section}.{name}", "must be positive")
    return value


def _nonnegative_integer(
    data: dict[str, JsonValue], name: str, path: Path, section: str
) -> int:
    value = _integer(_required(data, name, path), path, f"{section}.{name}")
    if value < 0:
        raise TrainingConfigError(path, f"{section}.{name}", "must be non-negative")
    return value


def _optional_nonnegative_integer(
    data: dict[str, JsonValue],
    name: str,
    path: Path,
    section: str,
    default: int,
) -> int:
    if name not in data:
        return default
    return _nonnegative_integer(data, name, path, section)


def _integer(value: JsonValue, path: Path, field: str) -> int:
    match value:
        case bool():
            raise TrainingConfigError(path, field, "must be an integer")
        case int() as number:
            return number
        case _:
            raise TrainingConfigError(path, field, "must be an integer")


def _optional_positive_integer(
    data: dict[str, JsonValue],
    name: str,
    path: Path,
    section: str,
    default: int,
) -> int:
    if name not in data:
        return default
    return _positive_integer(data, name, path, section)


def _optional_positive_integer_or_none(
    data: dict[str, JsonValue], name: str, path: Path, section: str
) -> int | None:
    if name not in data or data[name] is None:
        return None
    value = _integer(data[name], path, f"{section}.{name}")
    if value <= 0:
        raise TrainingConfigError(path, f"{section}.{name}", "must be positive or null")
    return value


def _positive_float(
    data: dict[str, JsonValue], name: str, path: Path, section: str
) -> float:
    value = _float(_required(data, name, path), path, f"{section}.{name}")
    if value <= 0.0:
        raise TrainingConfigError(path, f"{section}.{name}", "must be positive")
    return value


def _nonnegative_float(
    data: dict[str, JsonValue], name: str, path: Path, section: str
) -> float:
    value = _float(_required(data, name, path), path, f"{section}.{name}")
    if value < 0.0:
        raise TrainingConfigError(path, f"{section}.{name}", "must be non-negative")
    return value


def _optional_unit_interval_float(
    data: dict[str, JsonValue],
    name: str,
    path: Path,
    section: str,
    default: float,
) -> float:
    if name not in data:
        return default
    value = _float(_required(data, name, path), path, f"{section}.{name}")
    if not 0.0 < value < 1.0:
        raise TrainingConfigError(path, f"{section}.{name}", "must be in (0, 1)")
    return value


def _float(value: JsonValue, path: Path, field: str) -> float:
    match value:
        case bool():
            raise TrainingConfigError(path, field, "must be a number")
        case int() as number:
            return float(number)
        case float() as number:
            return number
        case _:
            raise TrainingConfigError(path, field, "must be a number")


def _paths(
    data: dict[str, JsonValue], name: str, path: Path, section: str
) -> tuple[Path, ...]:
    value = _required(data, name, path)
    match value:
        case list() as values if values:
            return tuple(
                Path(_path_string(item, path, f"{section}.{name}")) for item in values
            )
        case _:
            raise TrainingConfigError(
                path, f"{section}.{name}", "must be a non-empty array"
            )


def _path_string(value: JsonValue, path: Path, field: str) -> str:
    match value:
        case str() as text if text:
            return text
        case _:
            raise TrainingConfigError(path, field, "must contain non-empty strings")


def _positive_integer_tuple(
    data: dict[str, JsonValue], name: str, path: Path, section: str
) -> tuple[int, ...]:
    value = _required(data, name, path)
    match value:
        case list() as values if values:
            integers = tuple(
                _integer(item, path, f"{section}.{name}") for item in values
            )
            if min(integers) <= 0:
                raise TrainingConfigError(
                    path, f"{section}.{name}", "must contain positive integers"
                )
            return integers
        case _:
            raise TrainingConfigError(
                path, f"{section}.{name}", "must be a non-empty array"
            )


def _only_fields(
    data: dict[str, JsonValue], path: Path, section: str, expected: set[str]
) -> None:
    unexpected = set(data) - expected
    if unexpected:
        raise TrainingConfigError(
            path, section, f"unknown fields: {', '.join(sorted(unexpected))}"
        )
