from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from .common import (
    Context, Contract, Count, Currency, DecimalStr, Ids, IdStr, OmittableFieldsContract,
    Sha256Str, VerificationLevel,
)
from .plan import BasisCard, BoundaryPair, ChartSpec


Source = Literal["dsl", "python"]


class RunOut(Contract):
    candidate_manifest_id: IdStr
    log_id: IdStr
    exit_code: Literal[0]
    source: Source

    @field_validator("exit_code", mode="before")
    @classmethod
    def _integer_exit_code(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("exit_code must be an integer")
        return value


class VerifyIn(Contract):
    ctx: Context
    plan_sha256: Sha256Str
    candidate_manifest_id: IdStr
    basis_card: BasisCard
    source: Source


class MetricFact(Contract):
    metric_id: IdStr
    function_version: IdStr
    canonical_value: Annotated[DecimalStr, StringConstraints(max_length=64)] | None
    unit: IdStr
    currency: Currency | None
    period: Annotated[str, StringConstraints(max_length=64)] | None
    row_count: Count
    basis_id: IdStr
    source_step_id: IdStr
    status: Literal["ok", "unavailable"]
    reason_code: IdStr | None

    @model_validator(mode="after")
    def _valid_status(self) -> Self:
        if self.status == "ok":
            if self.canonical_value is None or self.reason_code is not None:
                raise ValueError("ok requires a canonical value and a null reason code")
        elif self.canonical_value is not None or self.reason_code is None:
            raise ValueError("unavailable requires a reason code and a null canonical value")
        return self


class ArtifactRecord(OmittableFieldsContract):
    id: IdStr
    sha256: Sha256Str
    bytes: Count
    media_type: Literal["application/json", "image/png"]
    source_step_id: IdStr
    source_table_id: IdStr = None
    chart_spec: ChartSpec = None


class ResultManifest(Contract):
    schema_version: Literal["rfc_0_2"]
    run_id: IdStr
    dataset_hashes: Annotated[list[Sha256Str], Field(min_length=1, max_length=2)]
    plan_sha256: Sha256Str
    engine_digest: Sha256Str
    metrics: Annotated[list[MetricFact], Field(max_length=32)]
    tables: Annotated[list[ArtifactRecord], Field(max_length=2)]
    charts: Annotated[list[ArtifactRecord], Field(max_length=1)]
    warnings: Ids
    verification_level: VerificationLevel
    basis_card: BasisCard
    boundary: BoundaryPair | None


class Published(Contract):
    result_id: IdStr
    result_sha256: Sha256Str
    metric_ids: Ids
    table_ids: Ids
    chart_ids: Annotated[Ids, Field(max_length=1)]
    replay_id: IdStr
    warning_codes: Ids
    verification_level: VerificationLevel
    basis_card: BasisCard


class EvidenceRef(OmittableFieldsContract):
    run_id: IdStr
    artifact_id: IdStr
    artifact_sha256: Sha256Str
    entry_id: IdStr
    column_id: IdStr = None


class AnswerBlock(Contract):
    claim_id: IdStr
    text: Annotated[str, StringConstraints(max_length=800)]
    evidence: Annotated[list[EvidenceRef], Field(max_length=8)]


class CompletedAnswer(Contract):
    status: Literal["completed", "degraded"]
    blocks: Annotated[list[AnswerBlock], Field(max_length=8)]
    published: Published


class SynthesisIn(Contract):
    ctx: Context
    published: Published
