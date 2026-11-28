from typing import Annotated, Self

from pydantic import Field, field_validator, model_validator

from .common import Column, Context, Contract, Count, Ids, IdStr


class ProfileIn(Contract):
    ctx: Context
    dataset_id: IdStr

    @model_validator(mode="after")
    def _known_dataset(self) -> Self:
        if self.dataset_id not in {dataset.id for dataset in self.ctx.datasets}:
            raise ValueError("dataset_id must reference a dataset in ctx")
        return self


class ProfileOut(Contract):
    profile_id: IdStr
    row_count: Annotated[Count, Field(le=200_000)]
    columns: Annotated[list[Column], Field(min_length=1, max_length=50)]
    issue_codes: Annotated[Ids, Field(max_length=32)]
    dataset_id: IdStr

    @field_validator("columns")
    @classmethod
    def _unique_column_ids(cls, columns: list[Column]) -> list[Column]:
        if len({column.id for column in columns}) != len(columns):
            raise ValueError("Column IDs must be unique")
        return columns

    @model_validator(mode="after")
    def _valid_columns(self) -> Self:
        for column in self.columns:
            if column.dataset_id != self.dataset_id:
                raise ValueError("Column dataset_id must match profile dataset_id")
            if column.null_count > self.row_count:
                raise ValueError("Column null_count must not exceed row_count")
            if column.nullable != (column.null_count > 0):
                raise ValueError("Column nullable must match whether null_count is positive")
        return self
