from typing import Annotated, Literal

from pydantic import (
    AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_serializer,
)

from agent_app.runtime_core.profile import normalize_published_at_column, normalize_text_columns


IdStr = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
Sha256Str = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
DecimalStr = Annotated[str, StringConstraints(pattern=r"^-?(0|[1-9][0-9]*)([.][0-9]+)?$")]
Kind = Literal["integer", "decimal", "text", "date", "timestamp", "boolean", "unknown"]
VerificationLevel = Literal["verified_dsl", "sandbox_audited"]
FailureCode = Literal[
    "INPUT_INVALID", "DATA_AMBIGUOUS", "SCHEMA_INVALID", "SYNTAX_ERROR",
    "COLUMN_MISMATCH", "TYPE_ERROR", "MISSING_OUTPUT", "POLICY_DENIED",
    "TIMEOUT", "RESOURCE_LIMIT", "BUDGET_EXHAUSTED", "PROVIDER_ERROR",
    "INFRA_ERROR", "CANCELLED", "INTERRUPTED", "INVARIANT_VIOLATION",
]
ShortStr = Annotated[str, StringConstraints(max_length=128)]
Currency = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
FiniteNumber = Annotated[float, Field(allow_inf_nan=False, strict=True)]
ScalarValue = ShortStr | Annotated[int, Field(strict=True)] | FiniteNumber | Annotated[bool, Field(strict=True)]
FieldValue = ScalarValue | None
Count = Annotated[int, Field(ge=0)]
Text = Annotated[str, StringConstraints(min_length=1, max_length=2000)]


def unique_ids(ids: list[str]) -> list[str]:
    if len(set(ids)) != len(ids):
        raise ValueError("IDs must be unique")
    return ids


Ids = Annotated[
    list[IdStr], Field(max_length=100, json_schema_extra={"uniqueItems": True}),
    AfterValidator(unique_ids),
]
FourIds = Annotated[Ids, Field(max_length=4)]


def _text_column_ids(ids: list[str]) -> list[str]:
    return list(normalize_text_columns(ids))


TextColumnIds = Annotated[list[IdStr], Field(max_length=64), AfterValidator(_text_column_ids)]


def _published_at_column_id(value: str) -> str:
    normalized = normalize_published_at_column(value)
    assert normalized is not None
    return normalized


PublishedAtColumnId = Annotated[IdStr, AfterValidator(_published_at_column_id)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class OmittableFieldsContract(Contract):
    """Use an unchecked None default for optional properties that reject explicit null."""

    @model_serializer(mode="wrap")
    def _omit_absent_fields(self, serialize):
        data = serialize(self)
        if data is None:
            return None
        for field in self.__class__.model_fields.keys() - self.model_fields_set:
            if field in data and data[field] is None:
                del data[field]
        return data


class Dataset(Contract):
    id: IdStr
    sha256: Sha256Str
    sheet: ShortStr | None
    parser_profile_id: IdStr
    header_row: Annotated[int, Field(ge=1, le=100)] = 1
    text_columns: TextColumnIds = Field(default_factory=list)
    published_at_column: PublishedAtColumnId | None = None

    @model_serializer(mode="wrap")
    def _omit_default_import_options(self, serialize):
        data = serialize(self)
        if self.header_row == 1:
            data.pop("header_row", None)
        if not self.text_columns:
            data.pop("text_columns", None)
        if self.published_at_column is None:
            data.pop("published_at_column", None)
        return data


class Context(Contract):
    run_id: IdStr
    datasets: Annotated[list[Dataset], Field(min_length=1, max_length=2)]
    policy_id: IdStr
    remaining_ms: Count
    plan_retry_count: Annotated[int, Field(ge=0, le=2)]
    heal_count: Annotated[int, Field(ge=0, le=2)]

    @field_validator("datasets")
    @classmethod
    def _unique_dataset_ids(cls, datasets: list[Dataset]) -> list[Dataset]:
        if len({dataset.id for dataset in datasets}) != len(datasets):
            raise ValueError("Dataset IDs must be unique")
        return datasets


class Column(Contract):
    id: IdStr
    label: ShortStr
    kind: Kind
    nullable: bool
    null_count: Count
    parse_errors: Count
    dataset_id: IdStr
    min_date: Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")] | None = None
    max_date: Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")] | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_date_bounds(self, serialize):
        data = serialize(self)
        if self.min_date is None:
            data.pop("min_date", None)
        if self.max_date is None:
            data.pop("max_date", None)
        return data


class Failure(Contract):
    code: FailureCode
    hint: Annotated[str, StringConstraints(max_length=512)]
    digest: Sha256Str
