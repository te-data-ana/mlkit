"""Shared chunked Pydantic validation for DataFrames."""

from collections.abc import Iterator
from typing import Any, Literal, overload

import pandas as pd
from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic_core import PydanticCustomError


def normalized_chunks(frame: pd.DataFrame) -> Iterator[tuple[int, pd.DataFrame]]:
    """Yield normalized records in bounded chunks with their row offsets.

    Args:
        frame: Input records to divide into chunks.

    Yields:
        Zero-based row offset and object-typed chunk with missing values as None.
    """
    for start in range(0, len(frame), 10_000):
        chunk = frame.iloc[start : start + 10_000].astype(object)
        yield start, chunk.where(chunk.notna(), None)


@overload
def validate_records(
    adapter: TypeAdapter[list[BaseModel]],
    records: list[dict[str, Any]],
    start: int,
    *,
    allow_missing: Literal[False] = False,
) -> list[BaseModel]: ...


@overload
def validate_records(
    adapter: TypeAdapter[list[BaseModel]],
    records: list[dict[str, Any]],
    start: int,
    *,
    allow_missing: Literal[True],
) -> list[BaseModel] | None: ...


def validate_records(
    adapter: TypeAdapter[list[BaseModel]],
    records: list[dict[str, Any]],
    start: int,
    *,
    allow_missing: bool = False,
) -> list[BaseModel] | None:
    """Validate records and report errors at their original DataFrame positions.

    Args:
        adapter: Pydantic adapter for a list of records.
        records: Records to validate.
        start: Zero-based position of the first record in the source frame.
        allow_missing: Suppress numeric type errors caused by missing values.

    Returns:
        Validated models, or None if all validation errors are suppressed.

    Raises:
        pydantic.ValidationError: If any unsuppressed validation errors remain.
    """
    missing = (
        {
            (row, column)
            for row, record in enumerate(records)
            for column, value in record.items()
            if value is None
        }
        if allow_missing
        else set()
    )
    try:
        return adapter.validate_python(records)
    except ValidationError as exc:
        errors = exc.errors(include_url=False)
        if allow_missing:
            errors = [
                error
                for error in errors
                if not (
                    len(error["loc"]) == 2
                    and isinstance(error["loc"][0], int)
                    and isinstance(error["loc"][1], str)
                    and error["loc"] in missing
                    and error["input"] is None
                    and error["type"] in {"float_type", "int_type"}
                )
            ]
            if not errors:
                return None
        for error in errors:
            error["loc"] = (error["loc"][0] + start, *error["loc"][1:])
            error["type"] = PydanticCustomError(
                error["type"], error["msg"], error.get("ctx")
            )
        raise ValidationError.from_exception_data(exc.title, errors) from exc
