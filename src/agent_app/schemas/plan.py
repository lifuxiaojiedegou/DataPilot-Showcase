from datetime import date
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StringConstraints, model_validator

from .common import (
    Column, Context, Contract, Currency, Failure, FieldValue, FiniteNumber, FourIds, Ids, IdStr,
    OmittableFieldsContract, ScalarValue, Sha256Str, ShortStr, Text,
)


class Filter(Contract):
    column_id: IdStr
    operator: Literal["eq", "ne", "lt", "lte", "gt", "gte", "is_null", "is_not_null", "in"]
    value: FieldValue | Annotated[list[ScalarValue], Field(min_length=1, max_length=100)]

    @model_validator(mode="after")
    def _valid_operand(self) -> Self:
        if self.operator == "in":
            if not isinstance(self.value, list):
                raise ValueError("in requires a list of values")
        elif self.operator in {"is_null", "is_not_null"}:
            if self.value is not None:
                raise ValueError("Null checks require a null value")
        elif self.value is None or isinstance(self.value, list):
            raise ValueError("Comparison requires a non-null scalar")
        return self


Filters = Annotated[list[Filter], Field(max_length=12)]


class SortKey(Contract):
    column_id: IdStr
    direction: Literal["asc", "desc"]


SortOrder = Annotated[list[SortKey], Field(min_length=1, max_length=4)]


class AggregateItem(Contract):
    output: IdStr
    reducer: Literal["count", "count_distinct", "sum", "mean", "median", "quantile", "min", "max"]
    column: IdStr | None
    count_mode: Literal["rows", "non_null"] | None
    filters: Filters
    quantile: Annotated[FiniteNumber, Field(ge=0, le=1)] | None

    @model_validator(mode="after")
    def _valid_reducer_options(self) -> Self:
        if (self.reducer == "count") != (self.count_mode is not None):
            raise ValueError("count_mode is required only for count")
        if self.column is None and (self.reducer != "count" or self.count_mode != "rows"):
            raise ValueError("column is required unless counting rows")
        if (self.reducer == "quantile") != (self.quantile is not None):
            raise ValueError("quantile is required only for the quantile reducer")
        return self


class ChartSpec(Contract):
    kind: Literal["line", "bar", "scatter", "histogram"]
    step_id: IdStr
    x: IdStr
    y: IdStr | None


class FillRule(Contract):
    column_id: IdStr
    value: ScalarValue


class Calendar(Contract):
    source_step: IdStr
    date_column: IdStr


class Deduplication(Contract):
    keys: Annotated[FourIds, Field(min_length=1)]
    order_by: SortOrder
    keep: Literal["first", "last"]


class DateTrunc(Contract):
    column_id: IdStr
    unit: Literal["week", "month", "quarter", "year"]
    output: IdStr


class PeriodShift(Contract):
    period_column: IdStr
    group_keys: FourIds
    unit: Literal["quarter", "month", "year"]
    direction: Literal["previous"]
    offset: Annotated[int, Field(ge=1, le=12)]
    columns: Annotated[Ids, Field(min_length=1, max_length=8)]
    aliases: Annotated[list[IdStr], Field(min_length=1, max_length=8)]
    keep_unmatched: bool

    @model_validator(mode="after")
    def _matching_aliases(self) -> Self:
        if len(self.columns) != len(self.aliases):
            raise ValueError("columns and aliases must have equal lengths")
        return self


class Alignment(Contract):
    mode: Literal["exact", "asof_backward"]
    left_time: IdStr
    right_time: IdStr
    left_keys: FourIds
    right_keys: FourIds
    keep_unmatched: bool
    tolerance_calendar_days: Annotated[int, Field(ge=0, le=31)] | None
    period_end_override_id: IdStr | None

    @model_validator(mode="after")
    def _valid_alignment(self) -> Self:
        if len(self.left_keys) != len(self.right_keys):
            raise ValueError("left_keys and right_keys must have equal lengths")
        if self.mode == "asof_backward" and self.tolerance_calendar_days is None:
            raise ValueError("asof_backward requires tolerance_calendar_days")
        if self.mode == "exact" and (
            self.tolerance_calendar_days is not None or self.period_end_override_id is not None
        ):
            raise ValueError("exact requires null tolerance_calendar_days and period_end_override_id")
        return self


class RiskFree(Contract):
    method: Literal["already_periodic", "annual_simple", "annual_compound", "explicit_zero"]
    column: IdStr | None
    source_id: IdStr | None


MetricName = Literal[
    "count", "sum", "mean", "median", "quantile", "difference", "relative_change",
    "period_return", "cumulative_return", "annual_volatility", "max_drawdown", "sharpe",
    "current_ratio", "debt_asset_ratio", "net_margin", "roe", "annualized_return",
    "pearson_correlation", "count_distinct",
]
Annualization = Annotated[int, Field(ge=1, le=366)]


class MetricCall(OmittableFieldsContract):
    output: IdStr
    name: MetricName
    fields: Annotated[Ids, Field(min_length=1, max_length=8)]
    auxiliary_outputs: Annotated[Ids, Field(max_length=8)]
    frequency: Literal["daily", "weekly", "monthly"] = None
    periods_per_year: Annualization = None
    risk_free: RiskFree = None


class Cleaning(OmittableFieldsContract):
    clean_rule: Literal["flag_missing", "drop_missing", "parse_typed", "flag_iqr", "flag_mad", "calendar_neighbor_spike"]
    action: Literal["mark", "remove", "normalize"]
    calendar: Calendar = None
    date_column: IdStr = None
    group_by: FourIds = None
    multiplier: Annotated[FiniteNumber, Field(gt=1)] = None
    domain: Literal["return", "rolling", "ordinary_values"] = None
    window: Annotated[int, Field(ge=2, le=1000)] = None

    @model_validator(mode="after")
    def _valid_calendar_spike_options(self) -> Self:
        if self.clean_rule == "calendar_neighbor_spike":
            required = {"calendar", "date_column", "group_by", "multiplier"}
            if self.action == "normalize" or not required.issubset(self.model_fields_set):
                raise ValueError("calendar_neighbor_spike requires mark/remove and calendar options")
        return self


def _valid_date(value: str) -> str:
    date.fromisoformat(value)
    return value


DateString = Annotated[
    str, StringConstraints(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"),
    Field(json_schema_extra={"format": "date"}), AfterValidator(_valid_date),
]


class Options(OmittableFieldsContract):
    filters: Filters = None
    group_by: FourIds = None
    order_by: SortOrder = None
    calendar: Calendar = None
    date_column: IdStr = None
    cleaning: Cleaning = None
    fill: Annotated[list[FillRule], Field(min_length=1, max_length=8)] = None
    deduplicate: Deduplication = None
    date_trunc: DateTrunc = None
    period_shift: PeriodShift = None
    alignment: Alignment = None
    aggregations: Annotated[list[AggregateItem], Field(min_length=1, max_length=12)] = None
    metrics: Annotated[list[MetricCall], Field(min_length=1, max_length=12)] = None
    currency: Currency = None
    timezone: Annotated[str, StringConstraints(max_length=64)] = None
    start: DateString = None
    end: DateString = None


Operation = Literal[
    "select", "filter", "sort", "clean", "align", "aggregate", "metric",
    "deduplicate", "fillna", "calendar_diff", "period_shift", "date_trunc",
]
_REQUIRED_OPTIONS: dict[Operation, tuple[str, ...]] = {
    "select": (),
    "filter": ("filters",),
    "sort": ("order_by",),
    "clean": ("cleaning",),
    "align": ("alignment",),
    "aggregate": ("aggregations", "group_by"),
    "metric": ("metrics",),
    "deduplicate": ("deduplicate",),
    "fillna": ("fill",),
    "calendar_diff": ("calendar", "date_column", "group_by"),
    "period_shift": ("period_shift",),
    "date_trunc": ("date_trunc",),
}


class Step(Contract):
    id: IdStr
    op: Operation
    inputs: Annotated[Ids, Field(min_length=1, max_length=2)]
    columns: Ids
    options: Options

    @model_validator(mode="after")
    def _valid_operation(self) -> Self:
        expected_inputs = 2 if self.op == "align" else 1
        if len(self.inputs) != expected_inputs:
            raise ValueError(f"{self.op} requires {expected_inputs} input(s)")
        missing = set(_REQUIRED_OPTIONS[self.op]) - self.options.model_fields_set
        if missing:
            raise ValueError(f"{self.op} requires options: {', '.join(sorted(missing))}")
        return self


class ResultField(Contract):
    field: IdStr
    source_field: IdStr
    type: Literal["decimal", "number", "integer", "string", "boolean", "array"]
    unit: Annotated[str, StringConstraints(min_length=1, max_length=24)] | None
    nullable: bool


class OutputSpec(Contract):
    kind: Literal["scalar", "table", "chart", "decision"]
    source: IdStr
    fields: Annotated[list[ResultField], Field(max_length=16)]
    key_columns: FourIds
    order_by: Annotated[list[SortKey], Field(max_length=4)]
    chart: ChartSpec | None


_BOUNDARY_STATUS = {
    "missing_field": "refused",
    "unsupported_forecast": "refused",
    "no_matching_rows": "empty",
    "zero_denominator": "undefined",
    "ambiguous_metric": "clarification",
    "no_published_report": "unavailable",
}


BoundaryStatus = Literal["refused", "empty", "undefined", "clarification", "unavailable"]
BoundaryReasonCode = Literal[
    "missing_field", "unsupported_forecast", "no_matching_rows", "zero_denominator",
    "ambiguous_metric", "no_published_report",
]


class BoundaryPair(Contract):
    status: BoundaryStatus
    reason_code: BoundaryReasonCode

    @model_validator(mode="after")
    def _valid_pair(self) -> Self:
        if self.status != _BOUNDARY_STATUS[self.reason_code]:
            raise ValueError("Boundary status and reason_code do not match")
        return self


class BoundaryRule(Contract):
    when: Literal["empty_rows", "zero_average_equity", "no_filing_at_cutoff"]
    step_id: IdStr
    observed_field: IdStr | None
    outcome: BoundaryPair


class PerItemFilter(Contract):
    output: IdStr
    filters: Filters


class BasisCard(OmittableFieldsContract):
    filters: Filters
    deduplication: Deduplication | None
    alignment: Alignment | None
    denominator: ShortStr | None
    annualization_k: Annualization | None
    warning_codes: Ids
    step_id: IdStr = None
    per_item_filters: Annotated[list[PerItemFilter], Field(max_length=12)] = None
    rag_sources: Annotated[list[ShortStr], Field(max_length=12)] = None


class PlanIn(Contract):
    ctx: Context
    question: Text
    available_columns: Annotated[list[Column], Field(max_length=24)]
    catalog_id: IdStr

    @model_validator(mode="after")
    def _valid_available_columns(self) -> Self:
        dataset_ids = {dataset.id for dataset in self.ctx.datasets}
        if any(column.dataset_id not in dataset_ids for column in self.available_columns):
            raise ValueError("Column dataset_id must reference a dataset in ctx")
        column_keys = {(column.dataset_id, column.id) for column in self.available_columns}
        if len(column_keys) != len(self.available_columns):
            raise ValueError("Column IDs must be unique within each dataset")
        return self


class PlanOut(Contract):
    route: Literal["dsl"]
    steps: Annotated[list[Step], Field(min_length=1, max_length=20)]
    result: OutputSpec
    boundary: BoundaryRule | None


class TerminalDecision(Contract):
    route: Literal["decision"]
    decision: BoundaryPair
    detail_ids: Ids


class TableOverview(Contract):
    route: Literal["table_overview"]
    dataset_id: IdStr
    column_ids: Annotated[Ids, Field(min_length=1, max_length=8)]


class PythonIntent(Contract):
    route: Literal["python"]
    goal: Text
    outside_dsl_reason: IdStr
    approval_id: IdStr
    result: OutputSpec
    basis_card: BasisCard
    invariants: Annotated[Ids, Field(min_length=1, max_length=12)]


PlanDecision = PlanOut | PythonIntent | TerminalDecision | TableOverview


class DslRunIn(Contract):
    ctx: Context
    plan: PlanOut
    plan_sha256: Sha256Str
    basis_card: BasisCard


class CodegenIn(OmittableFieldsContract):
    ctx: Context
    plan: PythonIntent
    sdk_version: IdStr
    business_definitions: Annotated[list[dict[str, str]], Field(max_length=8)] = None


class Candidate(Contract):
    python: Annotated[str, StringConstraints(min_length=1, max_length=12288)]

    @model_validator(mode="after")
    def _byte_limit(self) -> Self:
        if len(self.python.encode("utf-8")) > 12288:
            raise ValueError("Candidate must fit within 12 KiB of UTF-8")
        return self


class RunIn(Contract):
    ctx: Context
    attempt: Annotated[int, Field(ge=1, le=3)]
    plan_sha256: Sha256Str
    code_id: IdStr


class HealIn(OmittableFieldsContract):
    ctx: Context
    plan: PythonIntent
    previous_candidate: Candidate | None
    failure: Failure
    business_definitions: Annotated[list[dict[str, str]], Field(max_length=8)] = None
