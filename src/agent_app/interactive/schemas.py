"""Bounded contracts for interactive turns and checkpoint memory."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StringConstraints, field_validator, model_serializer, model_validator

from agent_app.schemas.common import (
    Contract, Count, FiniteNumber, FourIds, Ids, IdStr, PublishedAtColumnId, Sha256Str, ShortStr, Text, TextColumnIds,
    VerificationLevel,
)
from agent_app.schemas.plan import BasisCard, PlanOut


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("Value must contain non-whitespace characters")
    return value


BoundedText = Annotated[str, StringConstraints(min_length=1, max_length=128), AfterValidator(_nonblank)]
Clarifications = Annotated[dict[BoundedText, BoundedText], Field(max_length=16)]
OutputKind = Literal["scalar", "table", "chart", "decision"]


class DatasetPointer(Contract):
    dataset_id: IdStr
    version: Annotated[int, Field(gt=0)]
    sha256: Sha256Str
    sheet: ShortStr | None
    parser_profile_id: IdStr
    header_row: Annotated[int, Field(ge=1, le=100)] = 1
    text_columns: TextColumnIds = Field(default_factory=list)
    published_at_column: PublishedAtColumnId | None = None

    @model_serializer(mode="wrap")
    def _omit_default_disclosure_column(self, serialize):
        data = serialize(self)
        if self.published_at_column is None:
            data.pop("published_at_column", None)
        return data


class PublishedArtifactPointer(Contract):
    run_id: IdStr
    result_id: IdStr
    result_sha256: Sha256Str
    output_kind: OutputKind
    verification_level: VerificationLevel
    metric_ids: Annotated[Ids, Field(max_length=32)]
    table_ids: Annotated[Ids, Field(max_length=2)]
    chart_ids: Annotated[Ids, Field(max_length=1)]
    key_columns: FourIds
    field_names: Annotated[Ids, Field(max_length=16)]
    row_count: Count
    basis_card: BasisCard


class SessionSummary(Contract):
    session_id: BoundedText
    thread_id: BoundedText
    active_datasets: Annotated[list[DatasetPointer], Field(max_length=2)] = Field(default_factory=list)
    last_basis_card: BasisCard | None = None
    last_basis_run_id: IdStr | None = None
    published_artifacts: Annotated[list[PublishedArtifactPointer], Field(max_length=10)] = Field(default_factory=list)
    confirmed_clarifications: Clarifications = Field(default_factory=dict)


class ClarificationOption(Contract):
    id: IdStr
    label: Annotated[str, StringConstraints(min_length=1, max_length=134), AfterValidator(_nonblank)]
    impact: BoundedText


class ClarificationPrompt(Contract):
    interrupt_id: BoundedText
    thread_id: BoundedText
    source_run_id: IdStr
    clarification_fields: Annotated[Ids, Field(min_length=1, max_length=16)]
    prompt_text: Text
    options: Annotated[list[ClarificationOption], Field(max_length=51)] = Field(default_factory=list)
    question: Text
    authorize_python_requested: bool = False

    @model_serializer(mode="wrap")
    def _omit_default_python_authorization(self, serialize):
        data = serialize(self)
        if not self.authorize_python_requested:
            data.pop("authorize_python_requested", None)
        return data

    @model_validator(mode="after")
    def _limit_metric_options(self) -> Self:
        if self.clarification_fields != ["published_at_column"] and (
            len(self.options) > 16 or any(len(option.label) > 128 for option in self.options)
        ):
            raise ValueError("Metric clarification options exceed the allowed limits")
        return self


class ClarificationResponse(Contract):
    selected_option: BoundedText | None = None
    clarifications: Clarifications = Field(default_factory=dict)

    @model_validator(mode="after")
    def _require_response(self) -> Self:
        if self.selected_option is None and not self.clarifications:
            raise ValueError("Provide a selected option or clarification values")
        return self


RowKeyText = Annotated[str, StringConstraints(max_length=1024)]
RowKeyScalar = RowKeyText | int | FiniteNumber | bool | None
RowKeyPart = RowKeyScalar | Annotated[list[RowKeyScalar], Field(max_length=100)]
RowKey = Annotated[RowKeyText, StringConstraints(min_length=1)] | Annotated[
    tuple[RowKeyPart, ...], Field(min_length=1, max_length=4)
]


class RowFollowupRequest(Contract):
    run_id: IdStr
    artifact_id: IdStr
    row_key: RowKey
    column_id: IdStr | None = None
    question: Text | None = None

    @field_validator("row_key", mode="before")
    @classmethod
    def _normalize_composite_key(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value


class RagExcerpt(Contract):
    document_id: BoundedText
    text: Annotated[str, StringConstraints(min_length=1, max_length=512), AfterValidator(_nonblank)]


class TurnMemory(Contract):
    question: Annotated[str, StringConstraints(min_length=1, max_length=256)]
    status: BoundedText
    output_kind: BoundedText | None = None
    summary: Annotated[str, StringConstraints(min_length=1, max_length=320)] | None = None


class InvestigationStepResult(Contract):
    step_index: Annotated[int, Field(ge=1, le=8)]
    title: Annotated[str, StringConstraints(min_length=1, max_length=160), AfterValidator(_nonblank)]
    rationale: Annotated[str, StringConstraints(min_length=1, max_length=320), AfterValidator(_nonblank)]
    status: Literal["completed", "empty", "failed"]
    route: Literal["dsl", "python"] = "dsl"
    verification_level: VerificationLevel = "verified_dsl"
    basis_text: str = ""
    plan_sha256: Sha256Str | None = None
    output_kind: Literal["scalar", "table", "chart", "empty"] | None = None
    metrics: list[dict[str, object]] = Field(default_factory=list)
    table_columns: list[str] = Field(default_factory=list)
    table_rows: list[dict[str, object]] = Field(default_factory=list)
    table_units: dict[str, str] = Field(default_factory=dict)
    row_count: Count = 0
    elapsed_ms: Count = 0
    error_code: str | None = None


class InvestigationFinding(Contract):
    claim: Annotated[str, StringConstraints(min_length=1, max_length=500), AfterValidator(_nonblank)]
    evidence_steps: Annotated[list[Annotated[int, Field(ge=1, le=8)]], Field(max_length=8)] = Field(default_factory=list)


class InvestigationReport(Contract):
    goal: Annotated[str, StringConstraints(min_length=1, max_length=256), AfterValidator(_nonblank)]
    headline: Annotated[str, StringConstraints(min_length=1, max_length=256), AfterValidator(_nonblank)]
    summary: Annotated[str, StringConstraints(min_length=1, max_length=1600), AfterValidator(_nonblank)]
    grounded: bool = True
    verification_level: VerificationLevel = "verified_dsl"
    findings: Annotated[list[InvestigationFinding], Field(max_length=8)] = Field(default_factory=list)
    recommendations: Annotated[list[Annotated[str, StringConstraints(min_length=1, max_length=300)]], Field(max_length=5)] = Field(
        default_factory=list,
    )
    caveats: Annotated[list[Annotated[str, StringConstraints(min_length=1, max_length=300)]], Field(max_length=6)] = Field(
        default_factory=list,
    )
    steps: Annotated[list[InvestigationStepResult], Field(min_length=1, max_length=8)]
    next_questions: Annotated[list[Annotated[str, StringConstraints(min_length=1, max_length=160)]], Field(max_length=4)] = (
        Field(default_factory=list)
    )
    total_elapsed_ms: Count = 0
    model: str | None = None
    rag_sources: Annotated[list[BoundedText], Field(max_length=12)] = Field(default_factory=list)


class DynamicTurnContext(SessionSummary):
    """Planner input kept separate from the static prompt and tool schema."""

    rag_excerpts: Annotated[list[RagExcerpt], Field(max_length=8)] = Field(default_factory=list)
    prior_plan: PlanOut | None = None
    recent_turns: Annotated[list[TurnMemory], Field(max_length=6)] = Field(default_factory=list)
    user_preferences: dict[str, object] | None = None
