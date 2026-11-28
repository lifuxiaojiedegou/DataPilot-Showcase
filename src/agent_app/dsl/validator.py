"""Check M1 plans against authorized, frozen dataset profiles."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from typing import Literal

from agent_app.schemas import (
    BasisCard, Context, Filter, Kind, OutputSpec, PerItemFilter, PlanOut, ProfileOut, Step,
)

M1_SUPPORTED_OPS = frozenset({"select", "filter", "sort", "aggregate"})
_NUMERIC_KINDS = {"integer", "decimal"}
_NUMERIC_FIELD_TYPES = {"integer", "decimal", "number"}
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
}

PlanErrorCode = Literal["SCHEMA_INVALID", "COLUMN_MISMATCH", "TYPE_ERROR", "POLICY_DENIED", "BUDGET_EXHAUSTED"]


class PlanValidationError(ValueError):
    def __init__(self, code: PlanErrorCode, hint: str, *, plan_retry_count: int = 0) -> None:
        self.code = code
        self.hint = hint[:512]
        self.plan_retry_count = plan_retry_count
        super().__init__(self.hint)


@dataclass(frozen=True)
class ValidatedPlan:
    plan: PlanOut
    plan_sha256: str
    basis_card: BasisCard
    step_schemas: dict[str, dict[str, Kind]]
    used_dataset_ids: tuple[str, ...]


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


def _step_schema(step: Step, schema: dict[str, Kind]) -> dict[str, Kind]:
    options = step.options
    if options.model_fields_set != _OPTIONS_BY_OP[step.op]:
        raise PlanValidationError("SCHEMA_INVALID", "Step options do not match the M1 operation")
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

    result = {column_id: _column(schema, column_id) for column_id in options.group_by}
    for item in options.aggregations:
        if item.output in result:
            raise PlanValidationError("COLUMN_MISMATCH", "Aggregate output columns must be unique")
        _validate_filters(item.filters, schema)
        kind = _column(schema, item.column) if item.column is not None else None
        if item.reducer in {"count", "count_distinct"}:
            result[item.output] = "integer"
        elif item.reducer in {"sum", "mean", "median", "quantile"}:
            if kind not in _NUMERIC_KINDS:
                raise PlanValidationError("TYPE_ERROR", "The aggregate reducer requires a numeric column")
            result[item.output] = "decimal"
        else:
            result[item.output] = _column(schema, item.column)
    return result


def _validate_result(result: OutputSpec, schemas: Mapping[str, dict[str, Kind]]) -> None:
    schema = schemas.get(result.source)
    if schema is None:
        raise PlanValidationError("SCHEMA_INVALID", "The result must reference a plan step")
    if result.kind == "decision":
        raise PlanValidationError("POLICY_DENIED", "Decision results are outside M1")
    if not result.fields:
        raise PlanValidationError("SCHEMA_INVALID", "The result needs at least one output field")
    fields = {item.field for item in result.fields}
    if len(fields) != len(result.fields):
        raise PlanValidationError("COLUMN_MISMATCH", "Output field names must be unique")
    for item in result.fields:
        if item.type not in _OUTPUT_TYPES[_column(schema, item.source_field)]:
            raise PlanValidationError("TYPE_ERROR", "An output field type does not match its source column kind")
        if result.kind == "scalar" and item.type not in _NUMERIC_FIELD_TYPES:
            raise PlanValidationError("TYPE_ERROR", "Scalar fields must be representable as numeric metric facts")
    if not fields.issuperset(result.key_columns) or any(key.column_id not in fields for key in result.order_by):
        raise PlanValidationError("COLUMN_MISMATCH", "Result keys and order must refer to output field names")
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
        raise PlanValidationError("POLICY_DENIED", "M1 supports bar charts only")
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


def _basis_card(plan: PlanOut) -> BasisCard:
    reachable_ids = {plan.result.source}
    reachable_steps = []
    for step in reversed(plan.steps):
        if step.id in reachable_ids:
            reachable_steps.append(step)
            reachable_ids.update(step.inputs)
    reachable_steps.reverse()

    filters = [
        predicate for step in reachable_steps if step.op == "filter" for predicate in step.options.filters
    ]
    items = [item for step in reachable_steps if step.op == "aggregate" for item in step.options.aggregations]
    per_item = [PerItemFilter(output=item.output, filters=item.filters) for item in items if item.filters]
    if len(filters) > 12 or len(per_item) > 12:
        raise PlanValidationError("SCHEMA_INVALID", "Reachable filters exceed BasisCard limit of 12")
    return BasisCard(
        filters=filters,
        deduplication=None,
        alignment=None,
        denominator="valid_non_null_rows" if any(item.reducer == "mean" for item in items) else None,
        annualization_k=None,
        warning_codes=[],
        step_id=plan.result.source,
        **({"per_item_filters": per_item} if per_item else {}),
    )


def validate_plan(plan: PlanOut, *, ctx: Context, profiles: Mapping[str, ProfileOut]) -> ValidatedPlan:
    authorized = {dataset.id for dataset in ctx.datasets}
    for dataset_id, profile in profiles.items():
        if dataset_id not in authorized or profile.dataset_id != dataset_id:
            raise PlanValidationError("POLICY_DENIED", "A profile does not match an authorized dataset")
    if plan.boundary is not None:
        raise PlanValidationError("POLICY_DENIED", "Boundary rules are outside M1")

    step_schemas: dict[str, dict[str, Kind]] = {}
    used_datasets: dict[str, None] = {}
    single_row_steps: set[str] = set()
    for step in plan.steps:
        if step.op not in M1_SUPPORTED_OPS:
            raise PlanValidationError("POLICY_DENIED", "The operation is outside the M1 allowlist")
        if step.id in authorized or step.id in step_schemas or len(step.inputs) != 1:
            raise PlanValidationError("SCHEMA_INVALID", "M1 steps need distinct IDs and exactly one input")
        source = step.inputs[0]
        if source in authorized:
            if source not in profiles:
                raise PlanValidationError("SCHEMA_INVALID", "An input dataset is missing its profile")
            input_schema = {column.id: column.kind for column in profiles[source].columns}
            used_datasets[source] = None
        elif source in step_schemas:
            input_schema = step_schemas[source]
        elif any(source == candidate.id for candidate in plan.steps):
            raise PlanValidationError("SCHEMA_INVALID", "Step inputs must precede their consumers")
        else:
            raise PlanValidationError("POLICY_DENIED", "A step references an unauthorized input")
        step_schemas[step.id] = _step_schema(step, input_schema)
        if (step.op == "aggregate" and not step.options.group_by) or (
            step.op in {"select", "sort"} and source in single_row_steps
        ):
            single_row_steps.add(step.id)

    _validate_result(plan.result, step_schemas)
    if plan.result.kind == "scalar" and plan.result.source not in single_row_steps:
        raise PlanValidationError("SCHEMA_INVALID", "Scalar output requires a whole-table aggregate without group_by")
    basis_card = _basis_card(plan)
    canonical_plan = json.dumps(plan.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return ValidatedPlan(plan, hashlib.sha256(canonical_plan.encode("utf-8")).hexdigest(),
                         basis_card, step_schemas, tuple(used_datasets))
