"""Check DSL plans against authorized, frozen dataset profiles."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from typing import Literal

from agent_app.runtime_core.metrics import METRIC_REGISTRY, metric_output_kind
from agent_app.runtime_core.profile import (
    ProfileInputError,
    is_period_end_label,
    resolve_disclosure_column,
    validate_published_at_column_override,
)
from agent_app.runtime_core.tabular import NUMERIC_KEY_TYPES
from agent_app.schemas import (
    Alignment, BasisCard, BoundaryAnswer, BoundaryDetails, BoundaryPair, BoundaryRule, Calendar, Context, Filter,
    Kind, OutputSpec, PerItemFilter, PlanOut, ProfileOut, PythonIntent, ResultField, Step, TerminalDecision,
)

_NUMERIC_KINDS = {"integer", "decimal"}
_NUMERIC_FIELD_TYPES = {"integer", "decimal", "number"}
_UNIT_COMPATIBLE_METRICS = {"difference", "relative_change", "roe", "current_ratio", "debt_asset_ratio", "net_margin"}
_ORDERED_KINDS = _NUMERIC_KINDS | {"date", "timestamp", "text"}
_OUTPUT_TYPES = {
    "integer": _NUMERIC_FIELD_TYPES,
    "decimal": {"decimal", "number"},
    "text": {"string"},
    "date": {"string"},
    "timestamp": {"string"},
    "boolean": {"boolean"},
    "unknown": set(),
}
_OPTIONS_BY_OP = {
    "select": set(),
    "filter": {"filters"},
    "sort": {"order_by"},
    "aggregate": {"group_by", "aggregations"},
    "deduplicate": {"deduplicate"},
    "fillna": {"fill"},
    "calendar_diff": {"calendar", "date_column", "group_by"},
    "clean": {"cleaning"},
    "align": {"alignment"},
    "metric": {"metrics", "calendar", "date_column", "group_by"},
    "period_shift": {"period_shift"},
    "date_trunc": {"date_trunc"},
}
SUPPORTED_OPS = M2_SUPPORTED_OPS = M1_SUPPORTED_OPS = frozenset(_OPTIONS_BY_OP)
DISCLOSURE_AUDIT_INVARIANTS = frozenset({"published_at_alignment", "disclosure_dates_verified"})
NO_FILING_AT_CUTOFF_PUBLISHED_AT = "no_filing_at_cutoff_published_at"
REGISTERED_PYTHON_INVARIANTS = DISCLOSURE_AUDIT_INVARIANTS | {
    "finite_numbers", "non_negative", "bounded_0_1", "bounded_neg1_1",
    "monotonic_non_decreasing", "sum_equals_one", "row_keys_in_source",
}

PlanErrorCode = Literal["SCHEMA_INVALID", "COLUMN_MISMATCH", "TYPE_ERROR", "POLICY_DENIED", "BUDGET_EXHAUSTED"]
ColumnRef = tuple[str, str]
ColumnOrigin = ColumnRef | None
UnitCheck = tuple[str, tuple[ColumnRef, ...], ColumnRef | None]


@dataclass(frozen=True)
class PlanFeedbackDetail:
    """Planner-safe feedback made from static text and structural paths only."""

    reason: str
    location: str
    fix_hint: str


class PlanValidationError(ValueError):
    def __init__(
        self, code: PlanErrorCode, hint: str, *, plan_retry_count: int = 0,
        feedback: PlanFeedbackDetail | None = None,
    ) -> None:
        self.code = code
        self.hint = hint[:512]
        self.plan_retry_count = plan_retry_count
        self.feedback = feedback
        super().__init__(self.hint)


@dataclass(frozen=True)
class ZeroAverageEquityColumnRefs:
    roe_ref: ColumnRef
    avg_ref: ColumnRef
    opening_ref: ColumnRef
    closing_ref: ColumnRef
    net_income_ref: ColumnRef
    result_refs: Mapping[str, ColumnRef]


@dataclass(frozen=True)
class ValidatedPlan:
    plan: PlanOut
    plan_sha256: str
    basis_card: BasisCard
    step_schemas: dict[str, dict[str, Kind]]
    used_dataset_ids: tuple[str, ...]
    step_datasets: dict[str, frozenset[str]]
    step_origins: Mapping[str, Mapping[str, ColumnOrigin]]
    zero_average_equity_refs: ZeroAverageEquityColumnRefs | None = None


@dataclass(frozen=True)
class ValidatedPythonIntent:
    intent: PythonIntent
    plan_sha256: str
    basis_card: BasisCard
    used_dataset_ids: tuple[str, ...]
    invariants: tuple[str, ...]


def is_numeric_key_for_text_column(field: ResultField, profile: ProfileOut) -> bool:
    return field.type in NUMERIC_KEY_TYPES and any(
        column.kind == "text" and field.source_field in (column.id, column.label.strip().casefold())
        for column in profile.columns
    )


def _validate_result_field_references(result: OutputSpec, names: set[str]) -> None:
    bad_key = next((idx for idx, key in enumerate(result.key_columns) if key not in names), None)
    bad_order = next((idx for idx, key in enumerate(result.order_by) if key.column_id not in names), None)
    if bad_key is not None and bad_order is not None:
        detail = PlanFeedbackDetail(
            reason="result_keys_and_order_unknown_field",
            location="result.key_columns, result.order_by",
            fix_hint="Ensure every entry in result.key_columns and result.order_by matches a field name declared in result.fields.",
        )
    elif bad_order is not None:
        detail = PlanFeedbackDetail(
            reason="result_order_by_unknown_field",
            location=f"result.order_by[{bad_order}].column_id",
            fix_hint="Reference an output field name declared in result.fields (not a raw input column ID or dropped step column).",
        )
    elif bad_key is not None:
        detail = PlanFeedbackDetail(
            reason="result_key_columns_unknown_field",
            location=f"result.key_columns[{bad_key}]",
            fix_hint="Reference output field names declared in result.fields (not raw input column IDs or dropped step columns).",
        )
    else:
        return
    raise PlanValidationError(
        "COLUMN_MISMATCH", "Result keys and order must refer to output field names", feedback=detail,
    )


def _validate_python_output(result: OutputSpec) -> None:
    if result.kind == "decision":
        raise PlanValidationError("SCHEMA_INVALID", "Python requires scalar, table, or chart output")
    names = {field.field for field in result.fields}
    if not names or len(names) != len(result.fields):
        raise PlanValidationError("SCHEMA_INVALID", "Python output needs unique, non-empty fields")
    if result.kind == "scalar" and any(
        field.unit is not None and field.type not in _NUMERIC_FIELD_TYPES for field in result.fields
    ):
        raise PlanValidationError("TYPE_ERROR", "Non-numeric scalar fields must have no unit")
    _validate_result_field_references(result, names)
    if result.kind == "table" and not result.key_columns:
        raise PlanValidationError("SCHEMA_INVALID", "A table result needs at least one key column")
    chart = result.chart
    if result.kind != "chart":
        if chart is not None:
            raise PlanValidationError("SCHEMA_INVALID", "Chart metadata requires a chart result")
        return
    if chart is None or chart.step_id != result.source or chart.x == chart.y:
        raise PlanValidationError("SCHEMA_INVALID", "The chart requires distinct axes and the result source")
    if chart.kind != "bar":
        raise PlanValidationError("POLICY_DENIED", "Python supports bar charts only")
    x_fields = [field for field in result.fields if field.source_field == chart.x]
    y_fields = [field for field in result.fields if field.source_field == chart.y]
    if len(x_fields) != 1 or len(y_fields) != 1:
        raise PlanValidationError("COLUMN_MISMATCH", "Each chart axis must map to exactly one output field")
    if y_fields[0].type not in _NUMERIC_FIELD_TYPES:
        raise PlanValidationError("TYPE_ERROR", "The chart y field must be numeric")
    keys = set(result.key_columns) | {key.column_id for key in result.order_by}
    if not keys <= {x_fields[0].field, y_fields[0].field}:
        raise PlanValidationError("COLUMN_MISMATCH", "Chart keys and order must refer to plotted fields")


def _validate_frozen_disclosure_bindings(ctx: Context, profiles: Mapping[str, ProfileOut]) -> None:
    for dataset in ctx.datasets:
        if dataset.id in profiles and dataset.published_at_column is not None:
            try:
                validate_published_at_column_override(
                    dataset.published_at_column,
                    [column.model_dump() for column in profiles[dataset.id].columns],
                    dataset.text_columns,
                )
            except ProfileInputError as exc:
                raise PlanValidationError("POLICY_DENIED", str(exc)) from exc


def validate_python_intent(
    intent: PythonIntent, *, ctx: Context, profiles: Mapping[str, ProfileOut],
    authorized_python_approvals: frozenset[str] = frozenset(),
    authorized_period_end_overrides: frozenset[str] = frozenset(),
) -> ValidatedPythonIntent:
    dataset_ids = tuple(dataset.id for dataset in ctx.datasets)
    if any(dataset_id not in dataset_ids or profile.dataset_id != dataset_id
           for dataset_id, profile in profiles.items()):
        raise PlanValidationError("POLICY_DENIED", "A profile does not match an authorized dataset")
    if intent.approval_id not in authorized_python_approvals:
        raise PlanValidationError("POLICY_DENIED", "Python route requires explicit run-bound approval")
    if not REGISTERED_PYTHON_INVARIANTS.issuperset(intent.invariants):
        raise PlanValidationError("POLICY_DENIED", "Python intent declares an unregistered invariant")
    if set(dataset_ids) != profiles.keys():
        raise PlanValidationError("SCHEMA_INVALID", "An authorized dataset is missing its profile")
    _validate_frozen_disclosure_bindings(ctx, profiles)
    result = intent.result
    _validate_python_output(result)
    source_profiles = (profiles[result.source],) if result.source in profiles else profiles.values()
    if any(
        is_numeric_key_for_text_column(field, profile)
        for field in result.fields if field.field in result.key_columns
        for profile in source_profiles
    ):
        raise PlanValidationError("SCHEMA_INVALID", "Text key column cannot be declared as a numeric key")
    basis = intent.basis_card
    alignment = basis.alignment
    invariants = tuple(dict.fromkeys(
        "published_at_alignment" if name in DISCLOSURE_AUDIT_INVARIANTS else name for name in intent.invariants
    ))
    if alignment is not None and any(
        resolve_disclosure_column(profiles[dataset.id].columns, dataset.published_at_column) is not None
        and any(is_period_end_label(column.label) for column in profiles[dataset.id].columns)
        for dataset in ctx.datasets
    ) and "published_at_alignment" not in invariants:
        raise PlanValidationError("POLICY_DENIED", "Financial alignment requires the published_at_alignment invariant")
    override = alignment.period_end_override_id if alignment is not None else None
    if override is not None and (alignment.mode != "asof_backward" or alignment.right_time != "period_end"):
        raise PlanValidationError("POLICY_DENIED", "period_end_override_id applies only to period_end asof_backward alignment")
    if override is not None and override not in authorized_period_end_overrides:
        raise PlanValidationError("POLICY_DENIED", "period_end_override_id is not authorized for this run")
    if (override is not None) != ("look_ahead_override" in basis.warning_codes):
        raise PlanValidationError("SCHEMA_INVALID", "look_ahead_override must match the approved period-end override")
    canonical = json.dumps(
        intent.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    )
    return ValidatedPythonIntent(
        intent, hashlib.sha256(canonical.encode("utf-8")).hexdigest(), basis, dataset_ids, invariants,
    )


def _column(schema: Mapping[str, Kind], column_id: str | None) -> Kind:
    if column_id is None or column_id not in schema:
        raise PlanValidationError("COLUMN_MISMATCH", "A referenced column is absent from the input schema")
    return schema[column_id]


def _compatible_operand(value: object, kind: Kind) -> bool:
    if kind in _NUMERIC_KINDS:
        return type(value) is int or (type(value) is float and isfinite(value))
    if kind == "boolean":
        return type(value) is bool
    if not isinstance(value, str):
        return False
    if kind == "text":
        return True
    try:
        if kind == "date" and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            date.fromisoformat(value)
            return True
        if kind == "timestamp" and re.match(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}", value):
            datetime.fromisoformat(value)
            return True
    except ValueError:
        return False
    return False


def _validate_filters(filters: Sequence[Filter], schema: Mapping[str, Kind]) -> None:
    for predicate in filters:
        kind = _column(schema, predicate.column_id)
        if predicate.operator in {"is_null", "is_not_null"}:
            continue
        if predicate.operator in {"lt", "lte", "gt", "gte"} and kind not in _ORDERED_KINDS:
            raise PlanValidationError("TYPE_ERROR", "Ordered comparisons require an ordered column kind")
        operands = predicate.value if isinstance(predicate.value, list) else [predicate.value]
        if not all(_compatible_operand(value, kind) for value in operands):
            raise PlanValidationError("TYPE_ERROR", "A filter operand does not match its column kind")


def _calendar(step: Step) -> Calendar | None:
    if step.op in {"calendar_diff", "metric"}:
        return step.options.calendar
    if step.op == "clean" and step.options.cleaning.clean_rule == "calendar_neighbor_spike":
        return step.options.cleaning.calendar
    return None


def _calendar_groups(
    schema: Mapping[str, Kind], calendar_schema: Mapping[str, Kind], calendar: Calendar,
    date_column: str, group_by: Sequence[str], *, excluded: Sequence[str] = (),
) -> dict[str, Kind]:
    if _column(calendar_schema, calendar.date_column) != "date" or _column(schema, date_column) != "date":
        raise PlanValidationError("TYPE_ERROR", "Calendar and input date columns must have date kind")
    if not 1 <= len(group_by) <= 4 or len(set(group_by)) != len(group_by):
        raise PlanValidationError("SCHEMA_INVALID", "Calendar operations need one to four distinct group columns")
    if date_column in group_by or any(column_id in group_by for column_id in excluded):
        raise PlanValidationError("SCHEMA_INVALID", "Group columns must be distinct from date and value columns")
    return {column_id: _column(schema, column_id) for column_id in group_by}


def _validate_alignment(
    alignment: Alignment, left_schema: Mapping[str, Kind], right_schema: Mapping[str, Kind],
    right_origin: ColumnOrigin, right_datasets: frozenset[str],
    financial_dataset_ids: set[str], financial_published_at_origins: set[ColumnRef],
    period_end_origins: set[ColumnRef], authorized_overrides: frozenset[str],
) -> None:
    if len(alignment.left_keys) != len(alignment.right_keys):
        raise PlanValidationError("SCHEMA_INVALID", "Alignment key lists must have equal lengths")
    for left_key, right_key in zip(alignment.left_keys, alignment.right_keys):
        kinds = {_column(left_schema, left_key), _column(right_schema, right_key)}
        if len(kinds) != 1 and not kinds <= _NUMERIC_KINDS:
            raise PlanValidationError("TYPE_ERROR", "Alignment key kinds must match or both be numeric")
    time_kind = _column(left_schema, alignment.left_time)
    right_time_kind = _column(right_schema, alignment.right_time)
    if time_kind not in {"date", "timestamp"} or time_kind != right_time_kind:
        raise PlanValidationError("TYPE_ERROR", "Alignment time columns must share date or timestamp kind")

    override = alignment.period_end_override_id
    if right_origin is not None:
        right_datasets = right_datasets | {right_origin[0]}
    if override is not None:
        if alignment.mode != "asof_backward" or right_origin not in period_end_origins:
            raise PlanValidationError(
                "POLICY_DENIED", "period_end_override_id is only permitted for period_end asof_backward alignment",
            )
        if override not in authorized_overrides:
            raise PlanValidationError("POLICY_DENIED", "period_end_override_id is not authorized for this run")
    elif right_datasets & financial_dataset_ids and right_origin not in financial_published_at_origins:
        raise PlanValidationError(
            "POLICY_DENIED", "Financial alignment must use published_at rather than period_end or alternate dates",
        )


def _align_schema(step: Step, left_schema: dict[str, Kind], right_schema: dict[str, Kind]) -> dict[str, Kind]:
    result = left_schema.copy()
    for column_id in step.columns or right_schema:
        name = f"right__{column_id}"
        kind = _column(right_schema, column_id)
        if len(name) > 64 or name in result:
            raise PlanValidationError("COLUMN_MISMATCH", "An aligned right column is too long or collides")
        result[name] = kind
    return result


def _metric_schema(step: Step, schema: Mapping[str, Kind], calendar_schema: Mapping[str, Kind]) -> dict[str, Kind]:
    options = step.options
    if any(call.name not in METRIC_REGISTRY for call in options.metrics):
        raise PlanValidationError("POLICY_DENIED", "The metric is outside the audited financial metric registry")
    specs = [METRIC_REGISTRY[call.name] for call in options.metrics]
    mode = specs[0].mode
    if any(spec.mode != mode for spec in specs):
        raise PlanValidationError("SCHEMA_INVALID", "A metric step cannot mix row and series metrics")
    if mode == "series" and step.columns:
        raise PlanValidationError("SCHEMA_INVALID", "Series metric steps must use empty step columns")
    group_by = options.group_by or []
    if len(group_by) > 4 or len(set(group_by)) != len(group_by):
        raise PlanValidationError("SCHEMA_INVALID", "Metric grouping allows up to four distinct columns")
    if options.date_column is not None and _column(schema, options.date_column) != "date":
        raise PlanValidationError("TYPE_ERROR", "Metric date columns must have date kind")
    if options.calendar is not None and _column(calendar_schema, options.calendar.date_column) != "date":
        raise PlanValidationError("TYPE_ERROR", "Calendar date columns must have date kind")
    group_kinds = {column_id: _column(schema, column_id) for column_id in group_by}
    result = group_kinds if mode == "series" else {column_id: schema[column_id] for column_id in step.columns}
    for call, spec in zip(options.metrics, specs):
        if (
            (spec.requires_calendar and options.calendar is None)
            or (not spec.allows_calendar and options.calendar is not None)
            or spec.requires_date_column != (options.date_column is not None)
            or (not spec.allows_group_by and options.group_by is not None)
            or spec.requires_frequency != (call.frequency is not None)
            or spec.requires_periods_per_year != (call.periods_per_year is not None)
            or spec.requires_risk_free != (call.risk_free is not None)
            or len(call.fields) != spec.field_count
            or not spec.accepts_auxiliary_count(len(call.auxiliary_outputs))
        ):
            raise PlanValidationError("SCHEMA_INVALID", f"Metric options do not match {call.name} requirements")
        risk_free = call.risk_free
        if group_by and (
            options.date_column in group_by
            or set(group_by).intersection(call.fields)
            or (risk_free is not None and risk_free.column in group_by)
        ):
            raise PlanValidationError("SCHEMA_INVALID", "Metric group columns must be distinct from date, value, and risk-free columns")
        kinds = [_column(schema, column_id) for column_id in call.fields]
        if any(kind not in _NUMERIC_KINDS for kind in kinds):
            raise PlanValidationError("TYPE_ERROR", "Financial metrics require numeric input fields")
        if risk_free is not None:
            if (risk_free.method == "explicit_zero") != (risk_free.column is None):
                raise PlanValidationError("SCHEMA_INVALID", "Only explicit_zero requires a null risk-free column")
            if risk_free.method == "explicit_zero" and risk_free.source_id is not None:
                raise PlanValidationError("SCHEMA_INVALID", "explicit_zero requires a null risk-free source_id")
            if risk_free.column is not None and _column(schema, risk_free.column) not in _NUMERIC_KINDS:
                raise PlanValidationError("TYPE_ERROR", "Risk-free rates require a numeric input field")
        outputs = [call.output, *call.auxiliary_outputs]
        if len(set(outputs)) != len(outputs) or any(output in result for output in outputs):
            raise PlanValidationError("COLUMN_MISMATCH", "Metric output columns must be unique")
        result[call.output] = metric_output_kind(call.name, kinds)
        result.update(zip(call.auxiliary_outputs, spec.aux_kinds))
    return result


def _step_schema(
    step: Step, schema: dict[str, Kind], calendar_schema: Mapping[str, Kind], *, step_index: int,
) -> dict[str, Kind]:
    options = step.options
    if step.op == "select":
        if not step.columns:
            raise PlanValidationError("SCHEMA_INVALID", "A select step needs at least one column")
        return {column_id: _column(schema, column_id) for column_id in step.columns}
    for column_id in step.columns:
        _column(schema, column_id)
    if step.op == "filter":
        _validate_filters(options.filters, schema)
        return schema.copy()
    if step.op == "sort":
        for key in options.order_by:
            _column(schema, key.column_id)
        return schema.copy()
    if step.op == "deduplicate":
        rule = options.deduplicate
        if len(set(rule.keys)) != len(rule.keys):
            raise PlanValidationError("SCHEMA_INVALID", "Deduplication keys must be distinct")
        for column_id in rule.keys:
            _column(schema, column_id)
        for key in rule.order_by:
            if _column(schema, key.column_id) not in _ORDERED_KINDS:
                raise PlanValidationError("TYPE_ERROR", "Deduplication sort columns must have ordered kinds")
        return schema.copy()
    if step.op == "fillna":
        if len({rule.column_id for rule in options.fill}) != len(options.fill):
            raise PlanValidationError("SCHEMA_INVALID", "Fill rules must target distinct columns")
        for rule in options.fill:
            kind = _column(schema, rule.column_id)
            if not _compatible_operand(rule.value, kind) or (kind == "integer" and type(rule.value) is not int):
                raise PlanValidationError("TYPE_ERROR", "A fill value does not match its column kind")
        return schema.copy()
    if step.op == "date_trunc":
        trunc = options.date_trunc
        if _column(schema, trunc.column_id) not in {"date", "timestamp"}:
            raise PlanValidationError("TYPE_ERROR", "date_trunc requires a date or timestamp column")
        if trunc.output in schema:
            raise PlanValidationError("COLUMN_MISMATCH", "date_trunc output column must be new to the schema")
        return {**schema, trunc.output: "text"}
    if step.op == "period_shift":
        shift = options.period_shift
        period_kinds = {"date", "text", "integer"} if shift.unit == "year" else {"date", "text"}
        if _column(schema, shift.period_column) not in period_kinds:
            raise PlanValidationError("TYPE_ERROR", "The period column kind does not match the shift unit")
        if len(set(shift.group_keys)) != len(shift.group_keys) or shift.period_column in shift.group_keys:
            raise PlanValidationError("SCHEMA_INVALID", "Period shift group keys must be distinct from each other and the period")
        for column_id in shift.group_keys:
            _column(schema, column_id)
        if len(set(shift.aliases)) != len(shift.aliases) or any(alias in schema for alias in shift.aliases):
            raise PlanValidationError("COLUMN_MISMATCH", "Period shift aliases must be unique and new to the schema")
        return {**schema, **{alias: _column(schema, column_id) for column_id, alias in zip(shift.columns, shift.aliases)}}
    if step.op == "calendar_diff":
        group_kinds = _calendar_groups(
            schema, calendar_schema, options.calendar, options.date_column, options.group_by,
        )
        return {**group_kinds, options.date_column: "date"}
    if step.op == "clean":
        rule = options.cleaning
        if rule.clean_rule != "calendar_neighbor_spike" or rule.action not in {"mark", "remove"}:
            raise PlanValidationError("POLICY_DENIED", "The cleaning rule or action is outside the M2 allowlist")
        if len(step.columns) != 1:
            raise PlanValidationError("SCHEMA_INVALID", "Spike cleaning needs exactly one value column")
        if _column(schema, step.columns[0]) not in _NUMERIC_KINDS:
            raise PlanValidationError("TYPE_ERROR", "Spike cleaning requires a numeric value column")
        _calendar_groups(schema, calendar_schema, rule.calendar, rule.date_column, rule.group_by,
                         excluded=step.columns)
        if rule.action == "mark":
            if "is_spike" in schema:
                raise PlanValidationError("COLUMN_MISMATCH", "Spike cleaning cannot overwrite is_spike")
            return {**schema, "is_spike": "boolean"}
        return schema.copy()
    if step.op == "metric":
        return _metric_schema(step, schema, calendar_schema)

    result = {column_id: _column(schema, column_id) for column_id in options.group_by}
    for agg_index, item in enumerate(options.aggregations):
        if item.output in result:
            raise PlanValidationError(
                "COLUMN_MISMATCH", "Aggregate output columns must be unique",
                feedback=PlanFeedbackDetail(
                    reason="duplicate_aggregate_output",
                    location=f"steps[{step_index}].options.aggregations[{agg_index}].output",
                    fix_hint="Give this aggregation a unique output name that does not collide with "
                    "group_by or earlier aggregations in the same step.",
                ),
            )
        _validate_filters(item.filters, schema)
        kind = _column(schema, item.column) if item.column is not None else None
        if item.reducer in {"count", "count_distinct"}:
            result[item.output] = "integer"
        elif item.reducer == "sum":
            if kind not in _NUMERIC_KINDS:
                raise PlanValidationError("TYPE_ERROR", "The aggregate reducer requires a numeric column")
            result[item.output] = kind
        elif item.reducer in {"mean", "median", "quantile"}:
            if kind not in _NUMERIC_KINDS:
                raise PlanValidationError("TYPE_ERROR", "The aggregate reducer requires a numeric column")
            result[item.output] = "decimal"
        else:
            result[item.output] = _column(schema, item.column)
    return result


def _validate_result(
    result: OutputSpec, schemas: Mapping[str, dict[str, Kind]], result_refs: Mapping[str, ColumnRef],
    unit_checks: Sequence[UnitCheck], count_refs: set[ColumnRef], *, has_boundary: bool,
) -> None:
    if result.kind == "decision" and not has_boundary:
        raise PlanValidationError("SCHEMA_INVALID", "Decision output requires a BoundaryRule")
    schema = schemas.get(result.source)
    if schema is None:
        raise PlanValidationError("SCHEMA_INVALID", "The result must reference a plan step")
    if not result.fields and result.kind != "decision":
        raise PlanValidationError("SCHEMA_INVALID", "The result needs at least one output field")
    fields = {item.field for item in result.fields}
    if len(fields) != len(result.fields):
        raise PlanValidationError("COLUMN_MISMATCH", "Output field names must be unique")
    declared_units: dict[ColumnRef, set[str]] = {}
    for item in result.fields:
        if item.type not in _OUTPUT_TYPES[_column(schema, item.source_field)]:
            raise PlanValidationError("TYPE_ERROR", "An output field type does not match its source column kind")
        if result.kind in {"scalar", "decision"} and item.type not in _NUMERIC_FIELD_TYPES and item.unit is not None:
            raise PlanValidationError("TYPE_ERROR", "Non-numeric scalar fields must have no unit")
        if item.unit is not None:
            declared_units.setdefault(result_refs[item.source_field], set()).add(item.unit)
    for name, operands, output in unit_checks:
        refs = (*operands, output) if output is not None else operands
        units = {unit for ref in refs for unit in declared_units.get(ref, ())}
        count_flags = {ref in count_refs or "count" in declared_units.get(ref, ()) for ref in operands}
        if True in count_flags:
            units.add("count")
        if len(count_flags) > 1 or len(units) > 1:
            label = "ROE" if name == "roe" else name.replace("_", " ").capitalize()
            output_label = " and output" if output is not None else ""
            raise PlanValidationError("TYPE_ERROR", f"{label} operands{output_label} must have compatible units")
    _validate_result_field_references(result, fields)
    if result.kind == "decision" and (result.key_columns or result.order_by):
        raise PlanValidationError("SCHEMA_INVALID", "Decision output cannot declare key_columns or order_by")
    if result.kind == "table" and not result.key_columns:
        raise PlanValidationError("SCHEMA_INVALID", "A table result needs at least one key column")

    chart = result.chart
    if result.kind != "chart":
        if chart is not None:
            raise PlanValidationError("SCHEMA_INVALID", "Chart metadata requires a chart result")
        return
    if chart is None or chart.step_id != result.source:
        raise PlanValidationError("SCHEMA_INVALID", "The chart must reference the result source step")
    if chart.kind != "bar":
        raise PlanValidationError("POLICY_DENIED", "M2 supports bar charts only")
    _column(schema, chart.x)
    if _column(schema, chart.y) not in _NUMERIC_KINDS:
        raise PlanValidationError("TYPE_ERROR", "The chart y column must be numeric")
    if chart.x == chart.y:
        raise PlanValidationError("SCHEMA_INVALID", "A bar chart needs distinct axes")
    x_fields = [item.field for item in result.fields if item.source_field == chart.x]
    y_fields = [item.field for item in result.fields if item.source_field == chart.y]
    if len(x_fields) != 1 or len(y_fields) != 1:
        raise PlanValidationError("COLUMN_MISMATCH", "Each chart axis must map to exactly one output field")
    axis_fields = {x_fields[0], y_fields[0]}
    if not axis_fields.issuperset(result.key_columns) or any(key.column_id not in axis_fields for key in result.order_by):
        raise PlanValidationError("COLUMN_MISMATCH", "Chart keys and order must refer to plotted fields")


def _output_provenance(
    step: Step, output_schema: Mapping[str, Kind], input_origins: Mapping[str, ColumnOrigin],
    calendar_origins: Mapping[str, ColumnOrigin], financial_published_at_origins: set[ColumnRef],
) -> dict[str, ColumnOrigin]:
    origins = {column_id: input_origins.get(column_id) for column_id in output_schema}
    if step.op == "aggregate":
        for item in step.options.aggregations:
            origin = input_origins[item.column] if item.reducer in {"min", "max"} else None
            # A financial group is available only once its latest filing has been disclosed.
            if origin in financial_published_at_origins and (item.reducer == "min" or item.filters):
                origin = None
            origins[item.output] = origin
    elif step.op == "fillna":
        for rule in step.options.fill:
            origins[rule.column_id] = None
    elif step.op == "metric":
        for call in step.options.metrics:
            for column_id in (call.output, *call.auxiliary_outputs):
                origins[column_id] = None
    elif step.op == "calendar_diff":
        origins[step.options.date_column] = calendar_origins[step.options.calendar.date_column]
    return origins


def _reachable_steps(plan: PlanOut) -> list[Step]:
    reachable_ids = {plan.result.source}
    reachable_steps = []
    for step in reversed(plan.steps):
        if step.id in reachable_ids:
            reachable_steps.append(step)
            reachable_ids.update(step.inputs)
            calendar = _calendar(step)
            if calendar is not None:
                reachable_ids.add(calendar.source_step)
    reachable_steps.reverse()
    return reachable_steps


def _basis_card(plan: PlanOut, reachable_steps: Sequence[Step]) -> BasisCard:
    filters = [
        predicate for step in reachable_steps if step.op == "filter" for predicate in step.options.filters
    ]
    items = [item for step in reachable_steps if step.op == "aggregate" for item in step.options.aggregations]
    per_item = [PerItemFilter(output=item.output, filters=item.filters) for item in items if item.filters]
    if len(filters) > 12 or len(per_item) > 12:
        raise PlanValidationError("SCHEMA_INVALID", "Reachable filters exceed BasisCard limit of 12")
    deduplications = [step.options.deduplicate for step in reachable_steps if step.op == "deduplicate"]
    alignments = [step.options.alignment for step in reachable_steps if step.op == "align"]
    if len(deduplications) > 1 or len(alignments) > 1:
        raise PlanValidationError("SCHEMA_INVALID", "BasisCard allows at most one reachable deduplication and alignment")
    alignment = alignments[0] if alignments else None
    calls = [call for step in reachable_steps if step.op == "metric" for call in step.options.metrics]
    annualization_values = {call.periods_per_year for call in calls if call.periods_per_year is not None}
    if len(annualization_values) > 1:
        raise PlanValidationError("SCHEMA_INVALID", "Reachable metrics must have the same periods_per_year")
    labels = [METRIC_REGISTRY[call.name].denominator_label for call in calls]
    if any(item.reducer == "mean" for item in items):
        labels.append("valid_non_null_rows")
    denominators = []
    for label in dict.fromkeys(label for label in labels if label is not None):
        if len(", ".join([*denominators, label])) > 128:
            break
        denominators.append(label)
    warnings = ["look_ahead_override"] if alignment and alignment.period_end_override_id is not None else []
    if any(call.name == "sharpe" and call.risk_free.method == "explicit_zero" for call in calls):
        warnings.append("explicit_zero_risk_free")
    return BasisCard(
        filters=filters,
        deduplication=deduplications[0] if deduplications else None,
        alignment=alignment,
        denominator=", ".join(denominators) or None,
        annualization_k=next(iter(annualization_values), None),
        warning_codes=warnings,
        step_id=plan.result.source,
        **({"per_item_filters": per_item} if per_item else {}),
    )


_PLANNING_BOUNDARIES = frozenset({
    ("refused", "missing_field"),
    ("refused", "unsupported_forecast"),
    ("clarification", "ambiguous_metric"),
})
_BOUNDARY_OUTCOME_BY_WHEN = {
    "empty_rows": ("empty", "no_matching_rows"),
    "zero_average_equity": ("undefined", "zero_denominator"),
    "no_filing_at_cutoff": ("unavailable", "no_published_report"),
}


_FORECAST_INTENT = re.compile(
    r"预测|预计|预估|未来|实盘|后市|展望|下个月|下季度|明年|"
    r"\b(?:forecast|predict|prediction|projection|future|live price|real-time|next month|next quarter|next year)\b",
    re.IGNORECASE | re.ASCII,
)
_COMPARISON_INTENT = re.compile(
    r"最好|更好|最佳|最优|最差|哪个好|哪只.*好|哪家.*好|值得|推荐|合适|表现怎么样|表现好|"
    r"\b(?:best|better|worst|recommend|top pick|outperform)\b",
    re.IGNORECASE | re.ASCII,
)
_CHART_OR_ANALYSIS_INTENT = re.compile(
    r"数据图|趋势图|图表|画.*图|绘.*图|分析|各[^，。！？]*情况|"
    r"\b(?:chart|plot|graph|analy[sz]e|analysis)\b",
    re.IGNORECASE | re.ASCII,
)
_CONCRETE_METRIC = re.compile(
    r"总行数|行数|计数|总额|总和|求和|均值|平均|中位数|分位数|收益率|年化|夏普|波动率|回撤|"
    r"相关系数|净利率|资产负债率|流动比率|同比|环比|净利润|营收|销售额|"
    r"\b(?:pearson|roe|row count|count|sum|mean|average|median|sharpe|volatility|drawdown|correlation|"
    r"return|revenue|net income)\b",
    re.IGNORECASE | re.ASCII,
)
_TIME_CLARIFICATION_FIELDS = frozenset({"time_range", "date_range", "period", "start_date", "end_date"})
_VAGUE_TIME_INTENT = re.compile(
    r"最近|近期|近来|前阵子|这阵子|这段时间|之前|过去一段时间|"
    r"\b(?:recent|recently|lately|past period)\b",
    re.IGNORECASE | re.ASCII,
)
_EXPLICIT_TIME_RANGE = re.compile(
    r"(?:最近|过去|近)\s*(?:\d+|[一二两三四五六七八九十百]+)\s*(?:个\s*)?(?:[天日周月年]|星期|季度)|"
    r"\d{4}\s*[-/年]|\b(?:last|past)\s+\d+\s+(?:days?|weeks?|months?|years?|quarters?)\b",
    re.IGNORECASE | re.ASCII,
)


def _mentions_field(question: str, field: str) -> bool:
    if not field:
        return False
    if field.isascii():
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(field)}(?![A-Za-z0-9_])"
        return re.search(pattern, question, re.IGNORECASE | re.ASCII) is not None
    return field.casefold() in question.casefold()


def validate_decision(
    decision: TerminalDecision, *, ctx: Context, profiles: Mapping[str, ProfileOut], question: str,
) -> BoundaryAnswer:
    authorized = {dataset.id for dataset in ctx.datasets}
    for dataset_id, profile in profiles.items():
        if dataset_id not in authorized or profile.dataset_id != dataset_id:
            raise PlanValidationError("POLICY_DENIED", "A profile does not match an authorized dataset")
    pair = (decision.decision.status, decision.decision.reason_code)
    if pair not in _PLANNING_BOUNDARIES:
        raise PlanValidationError(
            "POLICY_DENIED", "Execution-time boundaries must be verified through DSL execution",
        )
    if pair == ("refused", "missing_field"):
        if not decision.detail_ids:
            raise PlanValidationError("SCHEMA_INVALID", "missing_field decision requires at least one missing field ID")
        present = {
            token
            for profile in profiles.values()
            for column in profile.columns
            for token in (column.id.casefold(), column.label.strip().casefold())
        }
        if any(field_id.casefold() in present for field_id in decision.detail_ids):
            raise PlanValidationError("SCHEMA_INVALID", "Claimed missing field exists in an authorized dataset")
        if not all(_mentions_field(question, field_id) for field_id in decision.detail_ids):
            raise PlanValidationError("POLICY_DENIED", "Every missing field must be mentioned in the question")
        details = BoundaryDetails(missing_fields=list(decision.detail_ids))
    elif pair == ("refused", "unsupported_forecast"):
        if decision.detail_ids:
            raise PlanValidationError("SCHEMA_INVALID", "unsupported_forecast decision requires empty detail_ids")
        if not _FORECAST_INTENT.search(question):
            raise PlanValidationError("POLICY_DENIED", "The question must request a forecast or live quote")
        details = BoundaryDetails()
    else:
        if not decision.detail_ids:
            raise PlanValidationError("SCHEMA_INVALID", "ambiguous_metric decision requires clarification fields")
        has_time_column = any(
            column.kind in ("date", "timestamp")
            for profile in profiles.values()
            for column in profile.columns
        )
        time_clarification_eligible = (
            has_time_column
            and bool(_VAGUE_TIME_INTENT.search(question))
            and not bool(_EXPLICIT_TIME_RANGE.search(question))
        )
        if set(decision.detail_ids).issubset(_TIME_CLARIFICATION_FIELDS):
            if not time_clarification_eligible:
                raise PlanValidationError(
                    "POLICY_DENIED", "Time clarification requires a vague time range and a date or timestamp column",
                )
        else:
            has_concrete_metric = bool(_CONCRETE_METRIC.search(question)) or any(
                _mentions_field(question, column.label.strip())
                for profile in profiles.values()
                for column in profile.columns
            )
            has_underspecified_intent = _COMPARISON_INTENT.search(question) or _CHART_OR_ANALYSIS_INTENT.search(question)
            if has_concrete_metric or not has_underspecified_intent:
                feedback = (
                    PlanFeedbackDetail(
                        reason="clarify_time_only",
                        location="detail_ids",
                        fix_hint='Metric is clear; use detail_ids ["time_range"] only.',
                    )
                    if has_concrete_metric and time_clarification_eligible else None
                )
                raise PlanValidationError(
                    "POLICY_DENIED",
                    "Metric clarification requires an underspecified comparison, chart, or analysis request",
                    feedback=feedback,
                )
        details = BoundaryDetails(clarification_fields=list(decision.detail_ids))
    return BoundaryAnswer(outcome=decision.decision, details=details, published=None)


def _validate_boundary(
    boundary: BoundaryRule,
    *,
    plan: PlanOut,
    reachable_ids: set[str],
    step_schemas: Mapping[str, dict[str, Kind]],
    column_refs: Mapping[str, dict[str, ColumnRef]],
    step_datasets: Mapping[str, frozenset[str]],
    published_at_upper_filtered: set[str],
    published_at_restricted_lower_or_eq: set[str],
    financial_dataset_ids: set[str],
) -> ZeroAverageEquityColumnRefs | None:
    if boundary.step_id not in step_schemas or boundary.step_id not in reachable_ids:
        raise PlanValidationError("SCHEMA_INVALID", "BoundaryRule must reference a reachable plan step")
    expected_pair = _BOUNDARY_OUTCOME_BY_WHEN[boundary.when]
    if (boundary.outcome.status, boundary.outcome.reason_code) != expected_pair:
        raise PlanValidationError("SCHEMA_INVALID", "BoundaryRule outcome does not match its trigger condition")
    if plan.result.kind not in {"scalar", "decision"}:
        raise PlanValidationError("SCHEMA_INVALID", "BoundaryRule requires scalar or decision output")
    if boundary.when == "zero_average_equity":
        if boundary.observed_field is None:
            raise PlanValidationError("SCHEMA_INVALID", "zero_average_equity requires observed_field")
        if _column(step_schemas[boundary.step_id], boundary.observed_field) not in _NUMERIC_KINDS:
            raise PlanValidationError("TYPE_ERROR", "zero_average_equity observed_field must be numeric")
        step = next(item for item in plan.steps if item.id == boundary.step_id)
        roe_call = next((
            call
            for call in (step.options.metrics if step.op == "metric" else ())
            if call.name == "roe" and call.auxiliary_outputs and call.auxiliary_outputs[0] == boundary.observed_field
        ), None)
        if roe_call is None:
            raise PlanValidationError(
                "SCHEMA_INVALID", "zero_average_equity must observe an roe average equity auxiliary output",
            )
        input_refs = column_refs[step.inputs[0]]
        step_refs = column_refs[step.id]
        result_refs = column_refs[plan.result.source]
        roe_ref = step_refs[roe_call.output]
        avg_ref = step_refs[boundary.observed_field]
        roe_fields = [field for field in plan.result.fields if result_refs[field.source_field] == roe_ref]
        if not roe_fields or any(not field.nullable for field in roe_fields):
            raise PlanValidationError("SCHEMA_INVALID", "zero_average_equity requires nullable fields for the triggering ROE")
        if not any(result_refs[field.source_field] == avg_ref for field in plan.result.fields):
            raise PlanValidationError("SCHEMA_INVALID", "zero_average_equity requires a field for the observed average equity")
        if any(
            field.field.casefold() == "roe" and result_refs[field.source_field] != roe_ref
            for field in plan.result.fields
        ):
            raise PlanValidationError("SCHEMA_INVALID", "The published ROE field must bind to the triggering ROE")
        return ZeroAverageEquityColumnRefs(
            roe_ref=roe_ref, avg_ref=avg_ref,
            opening_ref=input_refs[roe_call.fields[1]], closing_ref=input_refs[roe_call.fields[2]],
            net_income_ref=input_refs[roe_call.fields[0]], result_refs=result_refs,
        )
    if boundary.observed_field is not None:
        raise PlanValidationError("SCHEMA_INVALID", f"{boundary.when} requires null observed_field")
    if boundary.when == "no_filing_at_cutoff":
        if (
            not step_datasets[boundary.step_id] & financial_dataset_ids
            or boundary.step_id not in published_at_upper_filtered
            or boundary.step_id in published_at_restricted_lower_or_eq
        ):
            raise PlanValidationError(
                "POLICY_DENIED", "no_filing_at_cutoff requires an upper cutoff on published_at without equality or lower bounds",
                feedback=PlanFeedbackDetail(
                    reason=NO_FILING_AT_CUTOFF_PUBLISHED_AT,
                    location="boundary.step_id",
                    fix_hint="Use an upper cutoff on the disclosure date column without equality or lower bounds.",
                ),
            )
    return None


def validate_plan(
    plan: PlanOut, *, ctx: Context, profiles: Mapping[str, ProfileOut],
    authorized_period_end_overrides: frozenset[str] = frozenset(),
    allow_explicit_zero_risk_free: bool = False,
) -> ValidatedPlan:
    authorized = {dataset.id for dataset in ctx.datasets}
    for dataset_id, profile in profiles.items():
        if dataset_id not in authorized or profile.dataset_id != dataset_id:
            raise PlanValidationError("POLICY_DENIED", "A profile does not match an authorized dataset")
    _validate_frozen_disclosure_bindings(ctx, profiles)

    step_schemas: dict[str, dict[str, Kind]] = {}
    step_provenance: dict[str, dict[str, ColumnOrigin]] = {}
    # Dataset dependencies survive projections, while column provenance follows individual values.
    step_datasets: dict[str, frozenset[str]] = {}
    # Distinguish derived columns from reused names when comparing declared units.
    column_refs: dict[str, dict[str, ColumnRef]] = {}
    count_refs: set[ColumnRef] = set()
    unit_checks: list[UnitCheck] = []
    reachable_steps = _reachable_steps(plan)
    reachable_ids = {step.id for step in reachable_steps}
    dataset_schemas = {dataset_id: {column.id: column.kind for column in profile.columns}
                       for dataset_id, profile in profiles.items()}
    dataset_provenance = {dataset_id: {column_id: (dataset_id, column_id) for column_id in schema}
                          for dataset_id, schema in dataset_schemas.items()}
    for dataset_id, profile in profiles.items():
        column_refs[dataset_id] = dataset_provenance[dataset_id]
        step_datasets[dataset_id] = frozenset({dataset_id})
        count_refs.update(
            (dataset_id, column.id) for column in profile.columns if column.label.strip().lower() == "count"
        )
    used_datasets: dict[str, None] = {}
    single_row_steps: set[str] = set()
    published_at_upper_filtered: set[str] = set()
    published_at_restricted_lower_or_eq: set[str] = set()
    disclosure_columns = {
        dataset.id: resolve_disclosure_column(profiles[dataset.id].columns, dataset.published_at_column)
        for dataset in ctx.datasets if dataset.id in profiles
    }
    published_at_origins = {
        (dataset_id, column_id) for dataset_id, column_id in disclosure_columns.items() if column_id is not None
    }
    period_end_origins = {
        (dataset_id, column.id)
        for dataset_id, profile in profiles.items()
        if disclosure_columns[dataset_id] is not None
        for column in profile.columns
        if is_period_end_label(column.label)
    }
    financial_dataset_ids = {dataset_id for dataset_id, _ in period_end_origins}
    financial_published_at_origins = {
        origin for origin in published_at_origins if origin[0] in financial_dataset_ids
    } - period_end_origins
    protected_date_origins = published_at_origins | period_end_origins
    plan_step_ids = {step.id for step in plan.steps}
    if len(plan_step_ids) != len(plan.steps) or plan_step_ids & authorized:
        raise PlanValidationError("SCHEMA_INVALID", "Step IDs must be distinct from each other and from dataset IDs")

    def resolve(source: str) -> tuple[dict[str, Kind], Mapping[str, ColumnOrigin]]:
        if source in authorized:
            if source not in dataset_schemas:
                raise PlanValidationError("SCHEMA_INVALID", "An input dataset is missing its profile")
            used_datasets[source] = None
            return dataset_schemas[source], dataset_provenance[source]
        if source in step_schemas:
            return step_schemas[source], step_provenance[source]
        if source in plan_step_ids:
            raise PlanValidationError("SCHEMA_INVALID", "Step inputs must precede their consumers")
        raise PlanValidationError("POLICY_DENIED", "A step references an unauthorized input")

    for step_index, step in enumerate(plan.steps):
        if step.op not in SUPPORTED_OPS:
            raise PlanValidationError("POLICY_DENIED", "The operation is outside the DSL allowlist")
        expected_inputs = 2 if step.op == "align" else 1
        if len(step.inputs) != expected_inputs:
            raise PlanValidationError("SCHEMA_INVALID", "Step input count does not match the operation")
        present_options = step.options.model_fields_set
        allowed_options = _OPTIONS_BY_OP[step.op]
        if step.op == "metric":
            options_match = "metrics" in present_options and present_options <= allowed_options
        else:
            options_match = present_options == allowed_options
        if not options_match:
            raise PlanValidationError("SCHEMA_INVALID", "Step options do not match the operation")

        source = step.inputs[0]
        input_schema, input_origins = resolve(source)
        input_refs = column_refs[source]
        datasets = step_datasets[source]
        if step.op == "fillna" and any(
            input_origins.get(rule.column_id) in protected_date_origins for rule in step.options.fill
        ):
            raise PlanValidationError("POLICY_DENIED", "Cannot fill missing disclosure or period dates on financial data")
        if step.op == "align":
            right_source = step.inputs[1]
            right_schema, right_origins = resolve(right_source)
            right_datasets = step_datasets[right_source]
            alignment = step.options.alignment
            _validate_alignment(
                alignment, input_schema, right_schema, right_origins.get(alignment.right_time), right_datasets,
                financial_dataset_ids, financial_published_at_origins, period_end_origins,
                authorized_period_end_overrides,
            )
            datasets |= right_datasets
            output_schema = _align_schema(step, input_schema, right_schema)
            right_columns = step.columns or right_schema
            origins = {**input_origins, **{f"right__{column_id}": right_origins[column_id]
                                          for column_id in right_columns}}
            refs = {**input_refs, **{f"right__{column_id}": column_refs[right_source][column_id]
                                     for column_id in right_columns}}
        else:
            calendar = _calendar(step)
            calendar_schema, calendar_origins = resolve(calendar.source_step) if calendar is not None else ({}, {})
            output_schema = _step_schema(step, input_schema, calendar_schema, step_index=step_index)
            origins = _output_provenance(
                step, output_schema, input_origins, calendar_origins, financial_published_at_origins,
            )
            refs = {column_id: input_refs.get(column_id, (step.id, column_id)) for column_id in output_schema}
            if step.op == "aggregate":
                for item in step.options.aggregations:
                    ref = refs[item.output] = (step.id, item.output)
                    if item.reducer in {"count", "count_distinct"} or (
                        item.reducer in {"min", "max", "sum"} and input_refs[item.column] in count_refs
                        and (item.reducer != "sum" or output_schema[item.output] == "integer")
                    ):
                        count_refs.add(ref)
            elif step.op == "metric":
                for call in step.options.metrics:
                    risk_free = call.risk_free
                    if risk_free is not None:
                        if risk_free.method == "explicit_zero" and not allow_explicit_zero_risk_free:
                            raise PlanValidationError(
                                "POLICY_DENIED", "explicit_zero risk-free rate requires explicit user authorization",
                            )
                        if risk_free.source_id is not None:
                            origin = input_origins[risk_free.column]
                            source_datasets = {origin[0]} if origin is not None else datasets
                            if risk_free.source_id not in authorized or risk_free.source_id not in source_datasets:
                                raise PlanValidationError(
                                    "POLICY_DENIED",
                                    "Risk-free source_id must reference the authorized dataset providing the risk-free column",
                                )
                    output = refs[call.output] = (step.id, call.output)
                    for alias, kind in zip(call.auxiliary_outputs, METRIC_REGISTRY[call.name].aux_kinds):
                        refs[alias] = (step.id, alias)
                        if kind == "integer":
                            count_refs.add(refs[alias])
                    if call.name in _UNIT_COMPATIBLE_METRICS:
                        operands = tuple(input_refs[column_id] for column_id in call.fields)
                        if call.name == "difference" and all(ref in count_refs for ref in operands):
                            count_refs.add(output)
                        if call.name == "roe":
                            operands += tuple(refs[alias] for alias in call.auxiliary_outputs)
                        if step.id in reachable_ids:
                            unit_checks.append((call.name, operands, output if call.name == "difference" else None))
            elif step.op == "period_shift":
                shift = step.options.period_shift
                if input_origins.get(shift.period_column) in published_at_origins:
                    raise PlanValidationError(
                        "POLICY_DENIED", "Disclosure date column cannot also be used as period_shift period_column",
                    )
                company_origins = {
                    (dataset_id, column.id) for dataset_id in datasets for column in profiles[dataset_id].columns
                    if column.label.strip().lower() == "company_id"
                }
                if not company_origins.issubset(input_origins[column_id] for column_id in shift.group_keys):
                    raise PlanValidationError("POLICY_DENIED", "period_shift requires company_id grouping on financial data")
                for column_id, alias in zip(shift.columns, shift.aliases):
                    if input_refs[column_id] in count_refs:
                        count_refs.add(refs[alias])
            elif step.op == "calendar_diff":
                date_column = step.options.date_column
                refs[date_column] = (step.id, date_column)
            if calendar is not None:
                datasets |= step_datasets[calendar.source_step]
        step_schemas[step.id] = output_schema
        step_provenance[step.id] = origins
        step_datasets[step.id] = datasets
        column_refs[step.id] = refs
        mode = METRIC_REGISTRY[step.options.metrics[0].name].mode if step.op == "metric" else None
        whole_table = (step.op == "aggregate" or mode == "series") and not step.options.group_by
        preserves_rows = step.op in {"select", "sort", "date_trunc"} or mode == "row" or (
            step.op == "period_shift" and step.options.period_shift.keep_unmatched
        )
        published_at_operators = {
            pred.operator for pred in step.options.filters
            if input_origins.get(pred.column_id) in published_at_origins
        } if step.op == "filter" else set()
        if source in published_at_upper_filtered or published_at_operators & {"lt", "lte"}:
            published_at_upper_filtered.add(step.id)
        if source in published_at_restricted_lower_or_eq or published_at_operators & {"eq", "gt", "gte", "in"}:
            published_at_restricted_lower_or_eq.add(step.id)
        if whole_table or (preserves_rows and source in single_row_steps):
            single_row_steps.add(step.id)

    _validate_result(
        plan.result, step_schemas, column_refs.get(plan.result.source, {}), unit_checks, count_refs,
        has_boundary=plan.boundary is not None,
    )
    zero_average_equity_refs = None
    if plan.boundary is not None:
        zero_average_equity_refs = _validate_boundary(
            plan.boundary, plan=plan, reachable_ids=reachable_ids, step_schemas=step_schemas,
            column_refs=column_refs,
            step_datasets=step_datasets, financial_dataset_ids=financial_dataset_ids,
            published_at_upper_filtered=published_at_upper_filtered,
            published_at_restricted_lower_or_eq=published_at_restricted_lower_or_eq,
        )
    if (plan.result.kind == "scalar" or (plan.result.kind == "decision" and plan.result.fields)) and (
        plan.result.source not in single_row_steps
    ):
        raise PlanValidationError("SCHEMA_INVALID", "Scalar output requires a whole-table aggregate or metric without group_by")
    basis_card = _basis_card(plan, reachable_steps)
    canonical_plan = json.dumps(plan.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return ValidatedPlan(
        plan, hashlib.sha256(canonical_plan.encode("utf-8")).hexdigest(), basis_card, step_schemas,
        tuple(used_datasets), step_datasets, {**dataset_provenance, **step_provenance}, zero_average_equity_refs,
    )
