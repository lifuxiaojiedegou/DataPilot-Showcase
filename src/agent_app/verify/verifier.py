"""Audit collected results against approved contracts before publication."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

from pydantic import ValidationError

from agent_app.config import INPUT_MAX_BYTES, TIMEOUT_PROFILE_SEC
from agent_app.dsl.validator import ValidatedPlan, ValidatedPythonIntent, is_numeric_key_for_text_column
from agent_app.runtime_core.dsl_engine import (
    DSL_ENGINE_VERSION, _is_row_preserving_post_aggregate, _match_coverage,
    reachable_source_ids, timestamp_sort_key,
)
from agent_app.runtime_core.metrics import METRIC_REGISTRY
from agent_app.runtime_core.profile import (
    ProfileInputError,
    canonical_disclosure_value,
    is_period_end_label,
    parse_disclosure_instant,
    profile_cache_version,
    resolve_disclosure_column,
    validate_published_at_column_override,
)
from agent_app.runtime_core.tabular import (
    MAX_ROWS, NUMERIC_KEY_TYPES, SUPPORTED_PARSER_PROFILES, XLSX_PARSER_PROFILES, TabularInputError,
    TabularLimitError, iter_tabular_rows, result_key, source_column, source_key, source_value,
)
from agent_app.sandbox.collector import CollectedOutput, OutputRejected, _parse_json, _verify_png
from agent_app.sandbox.dsl_runner import DslRunOutcome
from agent_app.sandbox.executor import SandboxInfraError
from agent_app.schemas import (
    Alignment, ArtifactRecord, BasisCard, BoundaryPair, Dataset, Kind, MetricFact, OutputSpec, ProfileOut, Published,
    ResultField, ResultManifest, Step,
)
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord, IntakeError, load_authorized_dataset_bytes

if TYPE_CHECKING:
    from agent_app.sandbox.executor import RunResult, SandboxExecutor
    from agent_app.sandbox.python_runner import PythonRunOutcome

_RUN_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_IMAGE_DIGEST = re.compile(r"sha256:([0-9a-f]{64})")
_COLUMN_ID = re.compile(r"c[0-9]{2,}")
_DECIMAL = re.compile(r"-?(0|[1-9][0-9]*)([.][0-9]+)?")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"([.][0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})?"
)
_NUMERIC_FIELD_TYPES = {"integer", "decimal", "number"}
_ROW_LIMIT = 1000
_ARTIFACT_FILES = {
    "scalar": frozenset(),
    "decision": frozenset(),
    "table": frozenset({"table.json"}),
    "chart": frozenset({"plot-data.json", "chart.png"}),
}


class VerificationError(RuntimeError):
    def __init__(self, code: str, hint: str) -> None:
        super().__init__(hint)
        self.code = code
        self.hint = hint


@dataclass(frozen=True)
class VerifiedBundle:
    run_id: str
    manifest: ResultManifest
    published: Published
    published_dir: Path
    output_kind: Literal["scalar", "table", "chart", "decision"]
    scalar_fields: dict[str, dict[str, object]] | None
    table_data: dict[str, object] | None
    chart_data: dict[str, object] | None
    replay_manifest: dict[str, object]
    replay_sha256: str
    boundary: BoundaryPair | None = None
    pending_artifacts: tuple[tuple[str, str, int, Path], ...] | None = None
    publication_attempt: int | None = None


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _verified_basis_card(basis: BasisCard, rag_sources: Sequence[str] | None) -> BasisCard:
    if not rag_sources and basis.rag_sources is None:
        return basis
    data = basis.model_dump(exclude={"rag_sources"})
    if rag_sources:
        data["rag_sources"] = list(dict.fromkeys(rag_sources))
    return BasisCard.model_validate(data)


def _read_json(collected: CollectedOutput, name: str) -> dict:
    value = _parse_json(collected.data, name)
    if not isinstance(value, dict):
        raise VerificationError("SCHEMA_INVALID", "A result artifact must contain an object")
    return value


def _canonical_decimal(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) <= 64
        and _DECIMAL.fullmatch(value) is not None
        and not (value.startswith("-") and Decimal(value).is_zero())
    )


def _valid_cell(value: object, field: ResultField) -> bool:
    if value is None:
        return field.nullable
    if field.type == "decimal":
        return _canonical_decimal(value)
    if field.type == "number":
        return type(value) is float and math.isfinite(value)
    return type(value) is {"integer": int, "string": str, "boolean": bool}[field.type]


def _valid_python_cell(value: object, field: ResultField) -> bool:
    if value is None:
        return field.nullable
    if field.type == "array":
        return isinstance(value, list) and all(
            item is None or type(item) in {bool, int, str}
            or (type(item) is float and math.isfinite(item))
            for item in value
        )
    if field.type == "number" and type(value) is int:
        return True
    return _valid_cell(value, field)


def _audit_temporal_value(value: str, kind: Kind, output_kind: Literal["scalar", "table"]) -> None:
    pattern, parse = (_DATE, date.fromisoformat) if kind == "date" else (_TIMESTAMP, datetime.fromisoformat)
    try:
        if pattern.fullmatch(value) is None:
            raise ValueError("Expected an ISO date or timestamp")
        parse(value)
    except ValueError as exc:
        raise VerificationError("SCHEMA_INVALID", f"A {output_kind} {kind} is invalid") from exc


def _audit_metric_domains(validated: ValidatedPlan, rows: Sequence[dict]) -> None:
    spec = validated.plan.result
    steps = {step.id: step for step in validated.plan.steps}
    source = steps[spec.source]
    while source.op in {"select", "sort"}:
        source = steps.get(source.inputs[0])
        if source is None:
            return
    if source.op != "metric":
        return
    fields_by_source: dict[str, list[str]] = {}
    for field in spec.fields:
        fields_by_source.setdefault(field.source_field, []).append(field.field)

    def audit_bounds(row: dict, column: str, lower: int, upper: int, label: str) -> None:
        for name in fields_by_source.get(column, ()):
            value = row[name]
            if value is not None and not lower <= Decimal(str(value)) <= upper:
                raise VerificationError("INVARIANT_VIOLATION", f"A published {label} is outside its bounds")

    for call in source.options.metrics:
        output_fields = fields_by_source.get(call.output, ())
        for row in rows:
            if call.name == "pearson_correlation":
                audit_bounds(row, call.output, -1, 1, "correlation")
            elif call.name in {"sharpe", "annual_volatility"} and len(call.auxiliary_outputs) == 2:
                audit_bounds(row, call.auxiliary_outputs[1], 0, 1, "coverage")
            elif call.name == "max_drawdown":
                audit_bounds(row, call.output, 0, 1, "drawdown")
                if not call.auxiliary_outputs:
                    continue
                peak_col, trough_col = call.auxiliary_outputs
                peaks = [row[name] for name in fields_by_source.get(peak_col, ())]
                troughs = [row[name] for name in fields_by_source.get(trough_col, ())]
                dates = peaks + troughs
                for name in output_fields:
                    value = row[name]
                    if value is None:
                        invalid = any(day is not None for day in dates)
                    elif not peaks or not troughs:
                        continue
                    elif None in dates:
                        invalid = True
                    elif Decimal(str(value)).is_zero():
                        invalid = len(set(dates)) != 1
                    else:
                        invalid = max(peaks) >= min(troughs)
                    if invalid:
                        raise VerificationError(
                            "INVARIANT_VIOLATION", "Drawdown dates disagree with the published value"
                        )


def _audit_scalar(manifest: ResultManifest, validated: ValidatedPlan, summary: dict) -> dict:
    spec = validated.plan.result
    entries = summary.get("fields")
    names = {field.field for field in spec.fields}
    numeric_names = {field.field for field in spec.fields if field.type in _NUMERIC_FIELD_TYPES}
    facts = {fact.metric_id: fact for fact in manifest.metrics}
    if (
        not isinstance(entries, dict)
        or entries.keys() != names
        or facts.keys() != numeric_names
        or len(facts) != len(manifest.metrics)
    ):
        raise VerificationError("SCHEMA_INVALID", "Scalar fields and metrics must match the output plan")
    if summary.keys() != {"kind", "status", "fields"}:
        raise VerificationError("SCHEMA_INVALID", "Scalar summary has unexpected fields")
    steps = {step.id: step for step in validated.plan.steps}
    count_columns = {field.source_field for field in spec.fields if field.field in numeric_names}
    source = steps[spec.source]
    while (
        source is not None
        and source.op in {"select", "sort", "metric", "period_shift", "date_trunc"}
        and _is_row_preserving_post_aggregate(source.model_dump(mode="json"))
    ):
        if source.op in {"select", "metric"}:
            count_columns.intersection_update(source.columns)
        source = steps.get(source.inputs[0])
    if source is not None and source.op == "aggregate":
        count_columns.intersection_update(
            item.output for item in source.options.aggregations if item.reducer == "count"
        )
    else:
        count_columns.clear()
    source_schema = validated.step_schemas[spec.source]
    scalar_fields = {}
    for field in spec.fields:
        entry = entries[field.field]
        if (
            not isinstance(entry, dict)
            or entry.keys() != {"value", "unit", "row_count"}
            or entry["unit"] != field.unit
            or type(entry["row_count"]) is not int
            or entry["row_count"] < 0
        ):
            raise VerificationError("SCHEMA_INVALID", "A scalar value does not match its field contract")
        value = entry["value"]
        scalar_fields[field.field] = {"value": value, "unit": entry["unit"]}
        if field.field not in numeric_names:
            if not _valid_cell(value, field):
                raise VerificationError("SCHEMA_INVALID", "A scalar value does not match its field contract")
            kind = source_schema[field.source_field]
            if kind in {"date", "timestamp"} and value is not None:
                _audit_temporal_value(value, kind, "scalar")
            continue
        fact = facts[field.field]
        if (
            fact.source_step_id != spec.source
            or fact.function_version != DSL_ENGINE_VERSION
            or fact.basis_id != "basis"
            or fact.unit != (field.unit or "unitless").lower()
            or fact.currency != ("CNY" if field.unit == "CNY" else None)
        ):
            raise VerificationError("SCHEMA_INVALID", "A scalar value or metric does not match its field contract")
        canonical_value = fact.canonical_value
        if field.source_field in count_columns and (
            fact.status != "ok"
            or value is None
            or canonical_value is None
            or Decimal(canonical_value) != fact.row_count
        ):
            raise VerificationError(
                "INVARIANT_VIOLATION", "Count metrics cannot be unavailable or disagree with row count"
            )
        if not _valid_cell(value, field):
            raise VerificationError("SCHEMA_INVALID", "A scalar value or metric does not match its field contract")
        if value is None:
            matches = fact.status == "unavailable"
        elif fact.status != "ok" or not _canonical_decimal(canonical_value):
            matches = False
        elif field.type == "number":
            matches = value == float(canonical_value)
        else:
            matches = field.type in {"integer", "decimal"} and str(value) == canonical_value
        if not matches:
            raise VerificationError("INVARIANT_VIOLATION", "A scalar value disagrees with its metric evidence")
        if fact.row_count != entry["row_count"]:
            raise VerificationError("INVARIANT_VIOLATION", "A scalar row count disagrees with its metric evidence")
    _audit_metric_domains(validated, [{
        name: facts[name].canonical_value if name in facts else entry["value"]
        for name, entry in scalar_fields.items()
    }])
    return scalar_fields


def _check_record(
    record: ArtifactRecord,
    collected: CollectedOutput,
    *,
    artifact_id: str,
    source_step_id: str,
    media_type: str = "application/json",
) -> None:
    if (
        record.id != artifact_id
        or record.source_step_id != source_step_id
        or record.media_type != media_type
        or record.sha256 != collected.sha256
        or record.bytes != len(collected.data)
    ):
        raise VerificationError("INVARIANT_VIOLATION", "An artifact record disagrees with the collected file")


def _comparable(value: object, field: ResultField, source_kind: Kind | None = None) -> object:
    if value is None:
        return None
    if field.type == "decimal":
        return Decimal(value)
    if field.type == "array":
        return _canonical_json(value)
    if source_kind == "timestamp":
        try:
            return timestamp_sort_key(datetime.fromisoformat(value))
        except ValueError as exc:
            raise VerificationError("SCHEMA_INVALID", "A result timestamp is invalid") from exc
    return value


def _audit_rows(
    rows: list, fields: dict[str, ResultField], key_columns: Sequence[str], spec: OutputSpec,
    source_schema: dict[str, Kind] | None = None,
) -> None:
    keys_seen = set()
    previous = None
    valid_cell = _valid_cell if source_schema is not None else _valid_python_cell
    source_schema = source_schema or {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.keys() != fields.keys()
            or any(not valid_cell(row[name], field) for name, field in fields.items())
        ):
            raise VerificationError("SCHEMA_INVALID", "A result row does not match its declared fields")
        if key_columns:
            key = tuple(_comparable(row[name], fields[name]) for name in key_columns)
            if key in keys_seen:
                raise VerificationError("INVARIANT_VIOLATION", "Result keys must be unique")
            keys_seen.add(key)
        current = []
        for sort_key in spec.order_by:
            field = fields[sort_key.column_id]
            current.append(_comparable(row[field.field], field, source_schema.get(field.source_field)))
        if previous is not None:
            for before, after, sort_key in zip(previous, current, spec.order_by):
                if before == after:
                    continue
                if before is None or (after is not None and (before > after) == (sort_key.direction == "asc")):
                    raise VerificationError("INVARIANT_VIOLATION", "Result rows do not follow the declared order")
                break
        previous = current


def _read_table(spec: OutputSpec, summary: dict, output: CollectedOutput) -> dict:
    table = _read_json(output, "table.json")
    if table.keys() != {"columns", "key_columns", "units", "total_rows", "truncated", "rows"}:
        raise VerificationError("SCHEMA_INVALID", "Table artifact fields do not match the contract")
    fields = {field.field: field for field in spec.fields}
    columns = {
        name: {"type": field.type, **({"unit": field.unit} if field.unit is not None else {})}
        for name, field in fields.items()
    }
    units = {name: field.unit for name, field in fields.items() if field.unit is not None}
    rows, total, truncated = table["rows"], table["total_rows"], table["truncated"]
    if (
        columns != table["columns"]
        or units != table["units"]
        or table["key_columns"] != spec.key_columns
        or not isinstance(rows, list)
        or type(total) is not int
        or total < 0
        or type(truncated) is not bool
        or type(summary.get("total_rows")) is not int
        or type(summary.get("truncated")) is not bool
        or summary != {"kind": "table", "status": "ok", "total_rows": total, "truncated": truncated}
    ):
        raise VerificationError("SCHEMA_INVALID", "Table metadata does not match the output plan")
    return table


def _check_table_size(table: dict) -> None:
    rows, total, truncated = table["rows"], table["total_rows"], table["truncated"]
    if len(rows) != min(total, _ROW_LIMIT) or truncated != (total > _ROW_LIMIT):
        raise VerificationError("INVARIANT_VIOLATION", "Table row count or truncation is inconsistent")


def _audit_table(validated: ValidatedPlan, summary: dict, output: CollectedOutput) -> dict:
    spec = validated.plan.result
    table = _read_table(spec, summary, output)
    rows, total, truncated = table["rows"], table["total_rows"], table["truncated"]
    steps = {step.id: step for step in validated.plan.steps}
    source = steps[spec.source]
    while _is_row_preserving_post_aggregate(source.model_dump(mode="json")):
        source = steps.get(source.inputs[0])
        if source is None:
            break
    if source is not None and source.op == "aggregate" and source.options.group_by and (
        total > _ROW_LIMIT or truncated
    ):
        raise VerificationError("INVARIANT_VIOLATION", "Published grouped aggregate exceeds 1000 groups")
    if (
        source is not None and source.op == "metric" and source.options.group_by
        and METRIC_REGISTRY[source.options.metrics[0].name].mode == "series"
        and (total > _ROW_LIMIT or truncated)
    ):
        raise VerificationError("INVARIANT_VIOLATION", "Published grouped metric exceeds 1000 groups")
    _check_table_size(table)
    source_schema = validated.step_schemas[spec.source]
    fields = {field.field: field for field in spec.fields}
    _audit_rows(rows, fields, spec.key_columns, spec, source_schema)
    for field in spec.fields:
        if source_schema[field.source_field] == "date":
            for row in rows:
                if (value := row[field.field]) is not None:
                    _audit_temporal_value(value, "date", "table")
    _audit_metric_domains(validated, rows)
    return {**table, "table_sha256": _sha256(_canonical_json(rows))}


def _audit_plot_data(
    spec: OutputSpec, summary: dict, output: CollectedOutput,
    source_schema: dict[str, Kind] | None = None,
) -> dict:
    plot = _read_json(output, "plot-data.json")
    x = next(field for field in spec.fields if field.source_field == spec.chart.x)
    y = next(field for field in spec.fields if field.source_field == spec.chart.y)
    shape = {"type": "bar", "x": x.field, "y": y.field, "series_column": None, "unit": y.unit}
    points = plot.get("points")
    plotted = {x.field: x, y.field: y}
    if (
        plot.keys() != shape.keys() | {"points"}
        or any(plot.get(name) != value for name, value in shape.items())
        or not isinstance(points, list)
        or not 0 < len(points) <= _ROW_LIMIT
        or type(summary.get("point_count")) is not int
        or summary != {
            "kind": "chart", "status": "ok", "type": "bar",
            "x": x.field, "y": y.field, "point_count": len(points),
        }
        or not plotted.keys() >= set(spec.key_columns)
        or any(key.column_id not in plotted for key in spec.order_by)
    ):
        raise VerificationError("SCHEMA_INVALID", "Chart metadata does not match the output plan")
    key_columns = (spec.key_columns or [x.field]) if source_schema is not None else spec.key_columns
    _audit_rows(points, plotted, key_columns, spec, source_schema)
    if any(point[x.field] is None or point[y.field] is None for point in points):
        raise VerificationError("SCHEMA_INVALID", "A bar chart coordinate is null")
    return plot


def _chart_evidence(plot: dict, png: CollectedOutput, run_id: str) -> dict:
    return {
        **plot,
        "source_points_sha256": _sha256(_canonical_json(plot["points"])),
        "chart_sha256": png.sha256,
        "chart_rel_path": f"{run_id}/chart.png",
    }


def _audit_chart(spec: OutputSpec, summary: dict, outputs: dict, run_id: str, source_schema: dict[str, Kind]) -> dict:
    plot = _audit_plot_data(spec, summary, outputs["plot-data.json"], source_schema)
    png = outputs["chart.png"]
    _verify_png(png.data, None)
    return _chart_evidence(plot, png, run_id)


def _frozen_datasets(
    outcome: DslRunOutcome | PythonRunOutcome,
    validated: ValidatedPlan | ValidatedPythonIntent,
    records: Sequence[DatasetRecord],
) -> tuple[tuple[Dataset, int], ...]:
    reported = {record.dataset_id: (record.dataset, record.version) for record in records}
    frozen = outcome.dataset_identities
    executed = {dataset.id: (dataset, version) for dataset, version in frozen}
    if (
        not frozen
        or len(executed) != len(frozen)
        or len(reported) != len(records)
        or executed != reported
        or not executed.keys() >= set(validated.used_dataset_ids)
        or any(dataset.parser_profile_id not in SUPPORTED_PARSER_PROFILES for dataset, _ in frozen)
    ):
        raise VerificationError("INVARIANT_VIOLATION", "Frozen dataset records do not cover the approved plan")
    return frozen


def _audit_manifest(
    outcome: DslRunOutcome, validated: ValidatedPlan, frozen: tuple[tuple[Dataset, int], ...],
    *, rag_sources: Sequence[str] | None,
) -> tuple[ResultManifest, dict, list[dict]]:
    spec, outputs = validated.plan.result, outcome.outputs
    expected = _ARTIFACT_FILES[spec.kind] | {"result.json"}
    if expected - outputs.keys():
        raise VerificationError("MISSING_OUTPUT", "A required result file is missing")
    if outputs.keys() != expected:
        raise VerificationError("SCHEMA_INVALID", "The sandbox produced unexpected result files")
    if any(_sha256(item.data) != item.sha256 for item in outputs.values()):
        raise VerificationError("INVARIANT_VIOLATION", "A collected file failed its hash check")

    digest = _IMAGE_DIGEST.fullmatch(outcome.image_digest)
    if digest is None:
        raise VerificationError("INFRA_ERROR", "The trusted image identity is invalid")
    candidate = _read_json(outputs["result.json"], "result.json")
    if candidate.get("plan_sha256") != validated.plan_sha256:
        raise VerificationError("INVARIANT_VIOLATION", "Result plan hash does not match the executed plan")
    summary = candidate.pop("output", None)
    step_audit = _audit_step_evidence(candidate.pop("step_audit", []), validated)
    manifest = ResultManifest.model_validate({
        **candidate,
        "run_id": outcome.run_id,
        "dataset_hashes": [dataset.sha256 for dataset, _ in frozen],
        "plan_sha256": validated.plan_sha256,
        "engine_digest": digest[1],
        "verification_level": "verified_dsl",
        "basis_card": _verified_basis_card(validated.basis_card, rag_sources),
        "schema_version": "rfc_0_2",
    })
    if not isinstance(summary, dict):
        raise VerificationError("SCHEMA_INVALID", "Result summary does not match the plan")
    is_boundary = manifest.boundary is not None
    if validated.plan.boundary is None and is_boundary:
        raise VerificationError("SCHEMA_INVALID", "Unexpected boundary without a plan BoundaryRule")
    if validated.plan.boundary is not None:
        boundary_audit = next((entry for entry in step_audit if entry["op"] == "boundary"), None)
        if boundary_audit is None or boundary_audit["triggered"] != is_boundary:
            raise VerificationError("INVARIANT_VIOLATION", "Boundary trigger audit disagrees with manifest boundary")
    if spec.kind == "decision" and not is_boundary:
        raise VerificationError("SCHEMA_INVALID", "Decision output requires a triggered boundary")
    if is_boundary:
        if manifest.boundary != validated.plan.boundary.outcome:
            raise VerificationError("INVARIANT_VIOLATION", "Result boundary does not match the approved BoundaryRule")
        if (
            summary.get("kind") != "decision"
            or summary.get("status") != manifest.boundary.status
            or summary.get("reason_code") != manifest.boundary.reason_code
        ):
            raise VerificationError("SCHEMA_INVALID", "Boundary summary does not match the manifest boundary")
        if manifest.tables or manifest.charts or manifest.warnings != validated.basis_card.warning_codes:
            raise VerificationError("SCHEMA_INVALID", "Boundary manifest cannot include tables or charts")
        return manifest, summary, step_audit
    if summary.get("kind") != spec.kind or summary.get("status") != "ok":
        raise VerificationError("SCHEMA_INVALID", "Result summary does not match the plan")
    if (
        len(manifest.tables) != (spec.kind != "scalar")
        or len(manifest.charts) != (spec.kind == "chart")
        or (spec.kind != "scalar" and manifest.metrics)
        or manifest.warnings != validated.basis_card.warning_codes
    ):
        raise VerificationError("SCHEMA_INVALID", "Result manifest entries do not match the output kind")
    if manifest.tables:
        table, = manifest.tables
        use_plot = spec.kind == "chart"
        table_id, filename = ("plot_data", "plot-data.json") if use_plot else ("table", "table.json")
        _check_record(table, outputs[filename], artifact_id=table_id, source_step_id=spec.source)
        if table.source_table_id is not None or table.chart_spec is not None:
            raise VerificationError("INVARIANT_VIOLATION", "A table artifact has unexpected chart linkage")
    if manifest.charts:
        chart, = manifest.charts
        _check_record(
            chart, outputs["chart.png"], artifact_id="chart", source_step_id=spec.source,
            media_type="image/png",
        )
        if chart.source_table_id != table_id or chart.chart_spec != spec.chart:
            raise VerificationError("INVARIANT_VIOLATION", "Chart evidence does not link to the approved plot data")
    return manifest, summary, step_audit


def _valid_audit_count(value: object) -> bool:
    return type(value) is int and 0 <= value <= MAX_ROWS


def _audit_step_evidence(entries: object, validated: ValidatedPlan) -> list[dict]:
    plan = validated.plan
    reachable = reachable_source_ids(plan.model_dump(mode="json"))
    required = {}
    for step in plan.steps:
        if step.id not in reachable:
            continue
        if (
            step.op == "fillna"
            or (step.op == "clean" and step.options.cleaning.action == "remove")
            or (step.op == "align" and step.options.alignment.mode == "asof_backward")
        ):
            required[step.id] = step.op

    error = VerificationError("INVARIANT_VIOLATION", "Step audit evidence does not match the approved plan")
    if not isinstance(entries, list):
        raise error
    has_diagnostics = False
    has_boundary = False
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(step_id := entry.get("step_id"), str):
            raise error
        if entry.get("op") == "boundary":
            rule = plan.boundary
            observed = entry.get("observed_value")
            if (
                has_boundary
                or rule is None
                or step_id != rule.step_id
                or entry.keys() != {"step_id", "op", "when", "triggered", "step_row_count", "observed_value"}
                or entry["when"] != rule.when
                or type(entry["triggered"]) is not bool
                or not _valid_audit_count(entry["step_row_count"])
            ):
                raise error
            row_count, triggered = entry["step_row_count"], entry["triggered"]
            if rule.when in {"empty_rows", "no_filing_at_cutoff"}:
                valid = observed is None and triggered == (row_count == 0)
            elif row_count != 1:
                valid = observed is None and not triggered
            elif observed is None:
                valid = not triggered
            else:
                valid = _canonical_decimal(observed) and triggered == (Decimal(observed) == 0)
            if not valid:
                raise error
            has_boundary = True
            continue
        if entry.get("op") == "metric_diagnostics":
            diagnostics = entry.get("unavailable_cells")
            if (
                has_diagnostics
                or plan.result.kind != "table"
                or step_id != plan.result.source
                or entry.keys() != {"step_id", "op", "unavailable_cells"}
                or not isinstance(diagnostics, list)
                or not diagnostics
                or any(
                    not isinstance(cell, dict)
                    or cell.keys() != {"row_index", "key", "field", "reason_code"}
                    or type(cell["row_index"]) is not int
                    or not isinstance(cell["key"], dict)
                    or not isinstance(cell["field"], str)
                    or not isinstance(cell["reason_code"], str)
                    or _RUN_ID.fullmatch(cell["reason_code"]) is None
                    for cell in diagnostics
                )
            ):
                raise error
            has_diagnostics = True
            continue
        op = required.pop(step_id, None)
        if op is None or entry.get("op") != op:
            raise error
        if op == "fillna":
            filled = entry.get("per_column_filled")
            valid = (
                _valid_audit_count(entry.get("affected_rows"))
                and isinstance(filled, dict)
                and all(_valid_audit_count(count) for count in filled.values())
            )
        elif op == "clean":
            count, keys = entry.get("removed_count"), entry.get("removed_row_keys")
            valid = (
                entry.get("action") == "remove"
                and _valid_audit_count(count)
                and isinstance(keys, list)
                and len(keys) <= min(count, 100)
                and all(isinstance(key, dict) for key in keys)
            )
        else:
            total = entry.get("total_left_rows")
            matched, unmatched = entry.get("matched_rows"), entry.get("unmatched_rows")
            valid = (
                entry.get("mode") == "asof_backward"
                and all(_valid_audit_count(count) for count in (total, matched, unmatched))
                and matched + unmatched == total
                and entry.get("match_coverage") == _match_coverage(matched, total)
            )
        if not valid:
            raise error
    if required or (plan.boundary is not None and not has_boundary):
        raise error
    return entries


def _audit_decision(
    manifest: ResultManifest, validated: ValidatedPlan, summary: dict, step_audit: list[dict],
) -> dict:
    spec = validated.plan.result
    rule = validated.plan.boundary
    assert rule is not None and manifest.boundary is not None
    if summary.keys() != {"kind", "status", "reason_code", "fields"}:
        raise VerificationError("SCHEMA_INVALID", "Decision summary has unexpected fields")
    boundary_audit = next((entry for entry in step_audit if entry["op"] == "boundary"), None)
    if boundary_audit is None or not boundary_audit["triggered"]:
        raise VerificationError("INVARIANT_VIOLATION", "Boundary outcome lacks a triggered boundary audit entry")
    if spec.fields:
        scalar = _audit_scalar(
            manifest, validated, {"kind": "scalar", "status": "ok", "fields": summary["fields"]},
        )
    else:
        if summary["fields"] != {} or manifest.metrics:
            raise VerificationError("SCHEMA_INVALID", "Empty decision fields must not contain metrics")
        scalar = {}

    facts = {fact.metric_id: fact for fact in manifest.metrics}
    if rule.when == "empty_rows":
        if boundary_audit["step_row_count"] != 0:
            raise VerificationError("INVARIANT_VIOLATION", "empty_rows boundary requires zero matched rows")
        for field in spec.fields:
            value = scalar[field.field]["value"]
            if field.type == "integer" and field.unit == "count":
                if value != 0:
                    raise VerificationError("INVARIANT_VIOLATION", "empty_rows count field must be zero")
            elif value is not None:
                raise VerificationError("INVARIANT_VIOLATION", "empty_rows non-count field must be null")
    elif rule.when == "zero_average_equity":
        observed = boundary_audit["observed_value"]
        if boundary_audit["step_row_count"] != 1 or not _canonical_decimal(observed) or Decimal(observed) != 0:
            raise VerificationError("INVARIANT_VIOLATION", "zero_average_equity requires observed zero equity")
        average_equity = Decimal(observed)
        refs = validated.zero_average_equity_refs
        if refs is None:
            raise VerificationError("INVARIANT_VIOLATION", "zero_average_equity requires validated ROE provenance")
        published_refs = {field.field: refs.result_refs[field.source_field] for field in spec.fields}
        if not {refs.roe_ref, refs.avg_ref}.issubset(published_refs.values()):
            raise VerificationError("INVARIANT_VIOLATION", "zero_average_equity must publish its ROE and average equity")
        equities = {}
        for field in spec.fields:
            name = field.field
            ref, value = published_refs[name], scalar[name]["value"]
            if name.casefold() == "roe" and (ref != refs.roe_ref or value is not None):
                raise VerificationError("INVARIANT_VIOLATION", "The published ROE must be null and bind to the triggering ROE")
            if ref == refs.roe_ref:
                fact = facts.get(name)
                if value is not None or fact is None or fact.status != "unavailable" or fact.reason_code != "zero_denominator":
                    raise VerificationError("INVARIANT_VIOLATION", "zero_average_equity requires null ROE with zero_denominator")
            if ref == refs.avg_ref and (value is None or Decimal(str(value)) != average_equity):
                raise VerificationError("INVARIANT_VIOLATION", "Published average equity must equal observed zero equity")
            if ref in {refs.opening_ref, refs.closing_ref}:
                if value is None:
                    raise VerificationError("INVARIANT_VIOLATION", "Published opening and closing equity must be available")
                equity = Decimal(str(value))
                if equities.setdefault(ref, equity) != equity:
                    raise VerificationError("INVARIANT_VIOLATION", "Repeated projections of equity must agree")
        opening, closing = equities.get(refs.opening_ref), equities.get(refs.closing_ref)
        if opening is not None and closing is not None and (opening + closing) / Decimal(2) != average_equity:
            raise VerificationError("INVARIANT_VIOLATION", "Opening and closing equity do not average to observed equity")
    elif rule.when == "no_filing_at_cutoff":
        if boundary_audit["step_row_count"] != 0:
            raise VerificationError("INVARIANT_VIOLATION", "no_filing_at_cutoff requires zero visible filings")
        for field in spec.fields:
            value = scalar[field.field]["value"]
            if field.type == "integer" and field.unit == "count":
                if value != 0:
                    raise VerificationError("INVARIANT_VIOLATION", "no_filing_at_cutoff count field must be zero")
            elif value is not None:
                raise VerificationError("INVARIANT_VIOLATION", "no_filing_at_cutoff cannot publish a non-null filing figure")
    return scalar


def _audit_step_audit_consistency(
    validated: ValidatedPlan, step_audit: list[dict], *, table: dict | None, scalar: dict | None,
) -> None:
    if table is None and scalar is None:
        return
    spec = validated.plan.result
    steps = {step.id: step for step in validated.plan.steps}
    audit_by_step = {}
    for entry in step_audit:
        if entry["op"] == "boundary":
            continue
        if entry["op"] != "metric_diagnostics":
            audit_by_step[entry["step_id"]] = entry
            continue
        rows = table["rows"]
        nullable_fields = {field.field for field in spec.fields if field.nullable}
        seen = set()
        error = VerificationError("INVARIANT_VIOLATION", "Metric diagnostics disagree with the published table")
        for cell in entry["unavailable_cells"]:
            index, key, field = cell["row_index"], cell["key"], cell["field"]
            if not 0 <= index < len(rows) or field not in nullable_fields or (index, field) in seen:
                raise error
            row = rows[index]
            if row[field] is not None or key.keys() != set(spec.key_columns) or any(
                type(value) is not type(row[name]) or value != row[name] for name, value in key.items()
            ):
                raise error
            seen.add((index, field))

    def _trace_row_preserving(step_id: str, columns: set[str] | None = None) -> Step | None:
        step = steps.get(step_id)
        while step is not None and _is_row_preserving_post_aggregate(step.model_dump(mode="json")):
            if columns is not None and step.op in {"select", "metric"}:
                columns.intersection_update(step.columns)
            step = steps.get(step.inputs[0])
        return step

    original_columns = {field.source_field for field in spec.fields}
    source = _trace_row_preserving(spec.source, original_columns)
    agg = source if source is not None and source.op == "aggregate" else None
    align_step = _trace_row_preserving(agg.inputs[0]) if agg is not None else source
    if (
        align_step is None or align_step.op != "align" or align_step.options.alignment.mode != "asof_backward"
        or align_step.id not in audit_by_step
    ):
        return

    audit = audit_by_step[align_step.id]
    expected_align_rows = audit["total_left_rows" if align_step.options.alignment.keep_unmatched else "matched_rows"]
    error = VerificationError("INVARIANT_VIOLATION", "Step audit counts disagree with the published result")
    if table is not None:
        if agg is None:
            if table["total_rows"] != expected_align_rows:
                raise error
            return
        if table["total_rows"] > expected_align_rows:
            raise error
        if table["truncated"]:
            return
    elif agg is None or agg.options.group_by:
        return

    count_columns = {
        item.output for item in agg.options.aggregations
        if item.output in original_columns and item.reducer == "count"
        and item.count_mode == "rows" and not item.filters
    }
    right_group_columns = {
        column for column in agg.options.group_by if column in original_columns and column.startswith("right__")
    }
    right_fields = [field.field for field in spec.fields if field.source_field in right_group_columns]
    for field in spec.fields:
        if field.source_field not in count_columns:
            continue
        if scalar is not None:
            value = scalar[field.field]["value"]
            if value is None or Decimal(value) != expected_align_rows:
                raise error
        else:
            values = [row[field.field] for row in table["rows"]]
            if any(value is None for value in values):
                raise error
            counts = [Decimal(value) for value in values]
            if sum(counts) != expected_align_rows or any(
                sum(count for count, row in zip(counts, table["rows"]) if row[right_field] is not None)
                > audit["matched_rows"]
                for right_field in right_fields
            ):
                raise error


def _path_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _publish_files(
    root: Path, destination: Path, files: dict[str, bytes], check_budget: Callable[[], None] | None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".publish-") as temporary:
        stage = Path(temporary)
        for name, content in files.items():
            (stage / name).write_bytes(content)
        for attempt in range(5):
            if _path_exists(destination):
                raise VerificationError("INFRA_ERROR", "This run already has an immutable publication")
            if check_budget is not None:
                check_budget()
            try:
                stage.rename(destination)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (2**attempt))


@contextmanager
def _publication(
    run_id: str, published_root: Path, store: RunStore, check_budget: Callable[[], None] | None,
    *, expected_attempt: int | None = None, commit_publication: bool = True,
) -> Iterator[tuple[Path, Callable[[dict[str, bytes], dict[str, str]], tuple[tuple[str, str, int, Path], ...] | None]]]:
    if not _RUN_ID.fullmatch(run_id):
        raise VerificationError("INFRA_ERROR", "The run identity is invalid")
    root = Path(published_root).resolve()
    destination = root / run_id
    if _path_exists(destination):
        raise VerificationError("INFRA_ERROR", "This run already has an immutable publication")
    attempt_filter = {} if expected_attempt is None else {"expected_attempt": expected_attempt}
    created = False
    attached = False

    def owns_attempt() -> bool:
        if expected_attempt is None:
            return True
        current = store.get_run(run_id)
        return current is not None and current["attempt"] == expected_attempt

    def prepare(files: dict[str, bytes], hashes: dict[str, str]) -> tuple[tuple[str, str, int, Path], ...] | None:
        nonlocal attached, created
        if _path_exists(destination):
            raise VerificationError("INFRA_ERROR", "This run already has an immutable publication")
        if check_budget is not None:
            check_budget()
        store.attach_publication(run_id, destination, **attempt_filter)
        attached = True
        _publish_files(root, destination, files, check_budget)
        created = True
        if check_budget is not None:
            check_budget()
        artifacts = tuple(
            (name, hashes[name], len(content), destination / name) for name, content in files.items()
        )
        if not commit_publication:
            return artifacts
        store.publish_run_artifacts(run_id, artifacts, **attempt_filter)
        return None

    try:
        yield destination, prepare
    except Exception as exc:
        if isinstance(exc, VerificationError):
            error = exc
        elif isinstance(exc, (ValidationError, OutputRejected)):
            error = VerificationError("SCHEMA_INVALID", "Result artifacts failed schema validation")
        else:
            error = VerificationError("INFRA_ERROR", "Could not publish the audited result")
        try:
            if owns_attempt():
                try:
                    if created or (attached and _path_exists(destination)):
                        with suppress(FileNotFoundError):
                            shutil.rmtree(destination)
                finally:
                    dir_gone = not _path_exists(destination)
                    if created or dir_gone:
                        store.update_run_outcome(
                            run_id, "FAILED", error.code, error.hint, expected_status="RUNNING", **attempt_filter,
                        )
                        if attached and dir_gone:
                            store.clear_publication_dir(run_id, **attempt_filter)
        except (OSError, sqlite3.Error, RuntimeError, ValueError) as recovery_error:
            raise VerificationError("INFRA_ERROR", "Could not roll back the failed publication") from recovery_error
        if error is exc:
            raise
        raise error from exc
    except BaseException:
        with suppress(BaseException):
            if owns_attempt():
                error_code, error_hint = "INFRA_ERROR", "Publication was interrupted"
                if created or (attached and _path_exists(destination)):
                    with suppress(OSError):
                        shutil.rmtree(destination)
                dir_gone = not _path_exists(destination)
                existing = store.get_run(run_id)
                if existing is not None and existing["status"] == "SUCCEEDED":
                    if store.list_artifacts(run_id):
                        store.revoke_run_artifacts(run_id, error_code, error_hint, **attempt_filter)
                    else:
                        store.update_run_outcome(
                            run_id, "FAILED", error_code, error_hint, expected_status="SUCCEEDED", **attempt_filter,
                        )
                    if dir_gone:
                        store.clear_publication_dir(run_id, **attempt_filter)
                elif existing is not None and existing["status"] == "RUNNING":
                    if dir_gone:
                        store.update_run_outcome(
                            run_id, "FAILED", error_code, error_hint, expected_status="RUNNING", **attempt_filter,
                        )
                        store.clear_publication_dir(run_id, **attempt_filter)
                    else:
                        store.mark_runs_interrupted([run_id], **attempt_filter)
        raise


def verify_and_publish(
    run_outcome: DslRunOutcome,
    *,
    validated: ValidatedPlan,
    dataset_records: Sequence[DatasetRecord],
    published_root: Path,
    store: RunStore,
    check_budget: Callable[[], None] | None = None,
    commit_publication: bool = True,
    rag_sources: Sequence[str] | None = None,
) -> VerifiedBundle:
    run_id = run_outcome.run_id
    with _publication(
        run_id, published_root, store, check_budget, commit_publication=commit_publication,
    ) as (destination, prepare):
        if run_outcome.plan_sha256 != validated.plan_sha256:
            raise VerificationError("INVARIANT_VIOLATION", "Executed plan hash does not match the plan being published")
        outputs = run_outcome.outputs
        spec = validated.plan.result
        frozen = _frozen_datasets(run_outcome, validated, dataset_records)
        manifest, summary, step_audit = _audit_manifest(run_outcome, validated, frozen, rag_sources=rag_sources)
        scalar = table = chart = None
        effective_kind: Literal["scalar", "table", "chart", "decision"] = (
            "decision" if manifest.boundary is not None else spec.kind
        )
        if effective_kind == "decision":
            scalar = _audit_decision(manifest, validated, summary, step_audit)
        elif effective_kind == "scalar":
            scalar = _audit_scalar(manifest, validated, summary)
        elif effective_kind == "table":
            table = _audit_table(validated, summary, outputs["table.json"])
        else:
            chart = _audit_chart(spec, summary, outputs, run_id, validated.step_schemas[spec.source])
        _audit_step_audit_consistency(validated, step_audit, table=table, scalar=scalar)

        files = {name: item.data for name, item in outputs.items() if name != "result.json"}
        files["manifest.json"] = _canonical_json(manifest.model_dump(mode="json"))
        hashes = {name: _sha256(content) for name, content in files.items()}
        run = store.get_run(run_id)
        if run is None or run["status"] != "RUNNING":
            raise VerificationError("INFRA_ERROR", "Publication requires a running sandbox run")
        replay = {
            "run_id": run_id,
            "schema_version": manifest.schema_version,
            "datasets": [
                dict(
                    dataset.model_dump(mode="json"), version=version,
                    header_row=dataset.header_row, text_columns=list(dataset.text_columns),
                )
                for dataset, version in frozen
            ],
            "dataset_hashes": manifest.dataset_hashes,
            "plan": validated.plan.model_dump(mode="json"),
            "plan_sha256": validated.plan_sha256,
            "step_audit": step_audit,
            **({"scalar_fields": scalar} if effective_kind in {"scalar", "decision"} else {}),
            **({"boundary": manifest.boundary.model_dump(mode="json")} if manifest.boundary is not None else {}),
            "image_digest": run_outcome.image_digest,
            "engine_digest": manifest.engine_digest,
            "engine_version": DSL_ENGINE_VERSION,
            "dependency_lock": {"image_digest": run_outcome.image_digest},
            "timezone": None,
            "random_seed": None,
            "sort": {"stable": True, "text_order": "unicode_code_point", "nulls": "last"},
            "attempts": [{
                "attempt": run["attempt"],
                "source": "dsl",
                "exit_code": 0,
                "elapsed_ms": run_outcome.elapsed_ms,
                "container_start_ms": run_outcome.container_start_ms,
                "exec_ms": run_outcome.exec_ms,
                "collect_ms": run_outcome.collect_ms,
                "cleanup_ms": run_outcome.cleanup_ms,
            }],
            "verification_level": manifest.verification_level,
            "artifact_hashes": hashes.copy(),
            "artifact_ids": {
                "result": "manifest.json",
                "replay": "replay.json",
                **({"table": "table.json"} if table is not None else {}),
                **({"plot_data": "plot-data.json", "chart": "chart.png"} if chart is not None else {}),
            },
        }
        files["replay.json"] = _canonical_json(replay)
        hashes["replay.json"] = _sha256(files["replay.json"])
        published = Published(
            result_id="result", result_sha256=hashes["manifest.json"],
            metric_ids=[fact.metric_id for fact in manifest.metrics],
            table_ids=[record.id for record in manifest.tables],
            chart_ids=[record.id for record in manifest.charts],
            replay_id="replay", warning_codes=manifest.warnings,
            verification_level=manifest.verification_level, basis_card=manifest.basis_card,
        )
        return VerifiedBundle(
            run_id, manifest, published, destination, effective_kind, scalar, table, chart, replay,
            hashes["replay.json"], manifest.boundary, pending_artifacts=prepare(files, hashes),
            publication_attempt=run["attempt"] if not commit_publication else None,
        )


def _audit_python_scalar(
    spec: OutputSpec, summary: dict, plan_sha256: str,
) -> tuple[dict[str, dict[str, object]], list[MetricFact]]:
    entries = summary.get("fields")
    if (
        summary.keys() != {"kind", "status", "fields"}
        or not isinstance(entries, dict)
        or entries.keys() != {field.field for field in spec.fields}
    ):
        raise VerificationError("SCHEMA_INVALID", "Scalar fields do not match the output intent")
    scalar = {}
    facts = []
    for field in spec.fields:
        entry = entries[field.field]
        if (
            not isinstance(entry, dict)
            or entry.keys() != {"value", "unit", "row_count"}
            or entry["unit"] != field.unit
            or type(entry["row_count"]) is not int
            or entry["row_count"] < 0
            or not _valid_python_cell(entry["value"], field)
        ):
            raise VerificationError("SCHEMA_INVALID", "A scalar value does not match its field contract")
        value = entry["value"]
        scalar[field.field] = {"value": value, "unit": field.unit}
        if field.type not in _NUMERIC_FIELD_TYPES:
            continue
        canonical = None
        if value is not None:
            number = Decimal(str(value))
            canonical = "0" if number.is_zero() else format(number, "f")
            if not _canonical_decimal(canonical):
                raise VerificationError("SCHEMA_INVALID", "A scalar number cannot be represented as a metric")
        unit = (field.unit or "unitless").lower()
        if not _RUN_ID.fullmatch(unit):
            unit = "percent" if unit == "%" else f"unit_{_sha256(unit.encode('utf-8'))[:16]}"
        facts.append(MetricFact(
            metric_id=field.field,
            function_version="sandbox_py_v1",
            canonical_value=canonical,
            unit=unit,
            currency="CNY" if field.unit == "CNY" else None,
            period=None,
            row_count=entry["row_count"],
            basis_id=f"basis_{plan_sha256[:16]}",
            source_step_id=spec.source,
            status="unavailable" if value is None else "ok",
            reason_code="candidate_null" if value is None else None,
        ))
    return scalar, facts


def _frozen_audit_bytes(
    record: DatasetRecord, *, dataset_bytes: Mapping[str, bytes] | None, inputs_root: Path | None,
    store: RunStore, session_id: str,
) -> bytes:
    raw = None if dataset_bytes is None else dataset_bytes.get(record.dataset_id)
    if raw is None:
        try:
            authorized, raw = load_authorized_dataset_bytes(
                store, session_id=session_id, dataset_id=record.dataset_id,
                version=record.version, inputs_root=inputs_root,
            )
        except IntakeError as exc:
            raise VerificationError(exc.code, "Could not read the authorized audit dataset") from exc
        if authorized != record:
            raise VerificationError("INFRA_ERROR", "The audit dataset registration changed")
    if len(raw) != record.byte_size or _sha256(raw) != record.sha256:
        raise VerificationError("INFRA_ERROR", "The audit dataset does not match its frozen hash")
    return raw


@contextmanager
def _open_audit_source(
    record: DatasetRecord, *, dataset_bytes: Mapping[str, bytes] | None, inputs_root: Path | None,
    store: RunStore, session_id: str,
) -> Iterator[Iterator[list]]:
    if record.parser_profile_id in XLSX_PARSER_PROFILES:
        raise VerificationError("POLICY_DENIED", "Excel source auditing must run inside the sandbox")
    try:
        raw = _frozen_audit_bytes(
            record, dataset_bytes=dataset_bytes, inputs_root=inputs_root, store=store, session_id=session_id,
        )
        if csv.field_size_limit() < INPUT_MAX_BYTES:
            csv.field_size_limit(INPUT_MAX_BYTES)
        with TemporaryDirectory(prefix="python-audit-") as directory:
            path = Path(directory) / "snapshot"
            path.write_bytes(raw)
            with closing(iter_tabular_rows(
                path, parser_profile_id=record.parser_profile_id, sheet=record.sheet,
                header_row=record.header_row,
            )) as rows:
                yield rows
    except TabularInputError as exc:
        raise VerificationError("INPUT_INVALID", "Could not parse the frozen audit dataset") from exc
    except TabularLimitError as exc:
        raise VerificationError("RESOURCE_LIMIT", "The audit dataset exceeds parser limits") from exc


def _run_xlsx_audit(
    executor: SandboxExecutor, image_id: str, record: DatasetRecord, raw: bytes,
    session_id: str, deadline_monotonic: float | None, request: dict, target_count: int,
    on_audit_container: Callable[[RunResult], None] | None = None,
) -> list[int]:
    timeout = TIMEOUT_PROFILE_SEC
    if deadline_monotonic is not None:
        remaining = deadline_monotonic - time.monotonic()
        if remaining <= 0:
            raise VerificationError("BUDGET_EXHAUSTED", "Run budget exhausted during Excel source auditing")
        timeout = min(timeout, remaining)
    try:
        ticket = {
            "mode": "audit_source", "parser_profile_id": record.parser_profile_id,
            "sheet": record.sheet, "header_row": record.header_row, **request,
        }
        if request["action"] == "disclosures" and record.published_at_column is not None:
            # The legacy source audit resolves the canonical field name against the raw header.
            ticket = {
                "mode": "dsl_run", "plan": {"result": {"kind": "scalar"}},
                "datasets": [record.dataset.model_dump(mode="json")],
                "xlsx_disclosure_audit": request,
            }
        result = executor.run_container(
            ticket,
            image_id=image_id, inputs={"dataset.xlsx": raw}, session_id=session_id,
            dataset_id=record.dataset_id, dataset_version=record.version,
            timeout=timeout, deadline_monotonic=deadline_monotonic, finalize_on_success=True,
        )
    except SandboxInfraError as exc:
        raise VerificationError(exc.code, "Excel source audit sandbox failed") from exc
    if on_audit_container is not None and result.container_id is not None:
        on_audit_container(result)
    if result.error_code is not None or result.exit_code != 0:
        code = result.error_code or "EXEC_ERROR"
        if code == "EXEC_ERROR":
            code = {3: "RESOURCE_LIMIT", 4: "INPUT_INVALID"}.get(result.exit_code, "INFRA_ERROR")
        raise VerificationError(code, "Excel source audit sandbox failed")
    output = result.outputs.get("result.json")
    value = output.json_value if output is not None else None
    matches = value.get("matched_indices") if isinstance(value, dict) else None
    if (
        not isinstance(matches, list)
        or value.keys() - {"matched_indices", "header_matched"}
        or ("header_matched" in value and type(value["header_matched"]) is not bool)
        or (value.get("header_matched") is False and matches)
        or any(type(index) is not int or not 0 <= index < target_count for index in matches)
    ):
        raise VerificationError("INFRA_ERROR", "Excel source audit returned invalid match evidence")
    return matches


def _audit_source_keys(
    spec: OutputSpec, table: dict | None, records: Sequence[DatasetRecord],
    open_source: Callable, audit_xlsx_source: Callable, check_budget: Callable[[], None] | None,
    profiles: Mapping[str, ProfileOut],
) -> None:
    if table is None:
        raise VerificationError("INVARIANT_VIOLATION", "row_keys_in_source requires a table")
    fields = {field.field: field for field in spec.fields}
    keys = [fields[name] for name in spec.key_columns]
    source_records = [record for record in records if record.dataset_id == spec.source] or records
    for record in source_records:
        profile = profiles.get(record.dataset_id)
        for field in keys:
            if field.type not in NUMERIC_KEY_TYPES:
                continue
            if field.source_field in record.text_columns:
                raise VerificationError(
                    "INVARIANT_VIOLATION", "Text key column cannot be audited as a numeric key",
                )
            if profile is None:
                raise VerificationError(
                    "INVARIANT_VIOLATION", "Numeric key audit requires the frozen dataset profile",
                )
            if is_numeric_key_for_text_column(field, profile):
                raise VerificationError(
                    "INVARIANT_VIOLATION", "Text key column cannot be audited as a numeric key",
                )
    remaining = {
        tuple(result_key(row[field.field], field.type) for field in keys): row
        for row in table["rows"]
    }
    for record in source_records:
        if not remaining:
            break
        if record.parser_profile_id in XLSX_PARSER_PROFILES:
            targets = list(remaining)
            matches = audit_xlsx_source(record, {
                "action": "row_keys",
                "key_specs": [{"source_field": field.source_field, "type": field.type} for field in keys],
                "targets": [
                    _canonical_json([remaining[key][field.field] for field in keys]).decode("utf-8")
                    for key in targets
                ],
            }, len(targets))
            for index in matches:
                remaining.pop(targets[index], None)
            continue
        with open_source(record) as source:
            header = next(source)
            indices = [source_column(header, field.source_field) for field in keys]
            if None in indices:
                continue
            for index, cells in enumerate(source):
                if check_budget is not None and index % 1024 == 0:
                    check_budget()
                try:
                    key = tuple(
                        source_key(source_value(cells, source_index), field.type)
                        for source_index, field in zip(indices, keys)
                    )
                except (InvalidOperation, ValueError, RecursionError):
                    continue
                remaining.pop(key, None)
                if not remaining:
                    break
    if remaining:
        raise VerificationError("INVARIANT_VIOLATION", "A published row key is absent from the frozen inputs")


_DISCLOSURE_COLUMNS = ("company_id", "period_end", "published_at")
_DISCLOSURE_DATES = ("period_end", "published_at", "as_of_date")


def _disclosure_instant(value: object) -> datetime:
    return parse_disclosure_instant(value)


def _disclosure_key(reference: str, value: str) -> str | None:
    return canonical_disclosure_value(value) if reference in _DISCLOSURE_DATES else value


def _audit_observation_dates(
    entries: list[dict], key_values: Sequence[tuple[str, ...]], validated: ValidatedPythonIntent,
    record: DatasetRecord | None, fields: Sequence[str], single_source_disclosure_refs: frozenset[str],
    open_source: Callable, audit_xlsx_source: Callable, check_budget: Callable[[], None] | None,
) -> None:
    if single_source_disclosure_refs:
        for rule in validated.basis_card.filters:
            if (
                rule.column_id not in single_source_disclosure_refs
                or rule.operator not in {"lt", "lte", "eq", "in"}
            ):
                continue
            try:
                values = rule.value if isinstance(rule.value, list) else [rule.value]
                allowed = {_disclosure_instant(value) for value in values}
                upper = max(allowed)
            except (OverflowError, ValueError) as exc:
                raise VerificationError("INVARIANT_VIOLATION", "The approved disclosure cutoff is invalid") from exc
            for entry in entries:
                observed = _disclosure_instant(entry["as_of_date"])
                published = _disclosure_instant(entry["published_at"])
                latest = max(observed, published)
                if latest > upper or (rule.operator == "lt" and latest == upper) or (
                    rule.operator in {"eq", "in"} and published not in allowed
                ):
                    raise VerificationError(
                        "INVARIANT_VIOLATION", "A disclosure audit date falls outside the approved disclosure filter",
                    )
    if record is None:
        return
    remaining = {(*keys, canonical_disclosure_value(entry["as_of_date"])) for keys, entry in zip(key_values, entries)}

    if record.parser_profile_id in XLSX_PARSER_PROFILES:
        targets = sorted(remaining)
        matches = audit_xlsx_source(record, {
            "action": "row_keys",
            "key_specs": [
                *({"source_field": field, "type": "string"} for field in fields[:-1]),
                {"source_field": fields[-1], "type": "disclosure_instant"},
            ],
            "targets": [_canonical_json(target).decode("utf-8") for target in targets],
        }, len(targets))
        remaining.difference_update(targets[index] for index in matches)
    else:
        with open_source(record) as source:
            header = next(source)
            indices = [source_column(header, field) for field in fields]
            if None not in indices:
                for index, cells in enumerate(source):
                    if check_budget is not None and index % 1024 == 0:
                        check_budget()
                    observed_time = canonical_disclosure_value(source_value(cells, indices[-1]))
                    if observed_time is not None:
                        observed_keys = tuple(source_value(cells, column) for column in indices[:-1])
                        remaining.discard((*observed_keys, observed_time))
                    if not remaining:
                        break
    if remaining:
        raise VerificationError("INVARIANT_VIOLATION", "A disclosure observation is absent from the frozen left input")


def _match_financial_disclosures(
    record: DatasetRecord, entries: list[dict], key_values: Sequence[tuple[str, ...]],
    remaining: set[int], right_fields: tuple[str, ...], open_source: Callable,
    audit_xlsx_source: Callable, check_budget: Callable[[], None] | None,
) -> set[int]:
    fields = tuple(dict.fromkeys((*_DISCLOSURE_COLUMNS, *right_fields)))
    pending: dict[int, dict[tuple[str, ...], list[int]]] = {}
    for index in sorted(remaining):
        entry = entries[index]
        expected = {name: _disclosure_key(name, entry[name]) for name in _DISCLOSURE_COLUMNS}
        if None in expected.values():
            continue
        for name, key in zip(right_fields, key_values[index]):
            match_key = _disclosure_key(name, key) if name in _DISCLOSURE_COLUMNS else key
            if expected.setdefault(name, match_key) != match_key:
                break
        else:
            values = tuple(expected[name] for name in fields)
            pending.setdefault(entry["source_row_index"], {}).setdefault(values, []).append(index)
    if not pending:
        return set()
    if record.parser_profile_id in XLSX_PARSER_PROFILES:
        targets = [(row, values, indices) for row, items in pending.items() for values, indices in items.items()]
        matches = audit_xlsx_source(record, {
            "action": "disclosures",
            "fields": list(fields),
            "pending": [
                {"source_row_index": row, **dict(zip(fields, values))}
                for row, values, _ in targets
            ],
        }, len(targets))
        return {index for match in matches for index in targets[match][2]}

    matched = set()
    with open_source(record) as source:
        header = next(source)
        disclosure_source = record.published_at_column or "published_at"
        columns = [source_column(header, disclosure_source if name == "published_at" else name) for name in fields]
        if None in columns:
            return matched
        last = max(pending)
        for index, cells in enumerate(source, 1):
            if check_budget is not None and index % 1024 == 0:
                check_budget()
            expected = pending.get(index)
            if expected:
                observed = tuple(
                    canonical_disclosure_value(value) if name in {"period_end", "published_at"} else value
                    for name, value in zip(fields, (source_value(cells, column) for column in columns))
                )
                matched.update(expected.get(observed, ()))
            if index >= last:
                break
    return matched


def _financial_key_fields(
    keys: Sequence[str], labels: Sequence[str], columns: Mapping[str, str], disclosure_refs: frozenset[str],
) -> tuple[str, ...] | None:
    fields = []
    for key, label in zip(keys, labels):
        if key in disclosure_refs:
            fields.append("published_at")
            continue
        column_ids = [column_id for column_id, name in columns.items() if name == label]
        reserved = label in {"published_at", "source_row_index"}
        if key in columns and (len(column_ids) != 1 or label in columns or reserved):
            fields.append(key)
        elif reserved:
            if len(column_ids) != 1:
                return None
            fields.append(column_ids[0])
        else:
            fields.append(label)
    return tuple(fields)


def _audit_published_disclosures(
    rows: Sequence[dict], fields: Sequence[ResultField], entries: list[dict], key_values: Sequence[tuple[str, ...]],
    alignment: Alignment | None, left_labels: Mapping[str, str],
    right_profiles: Sequence[tuple[Mapping[str, str], frozenset[str]]],
) -> None:
    aliases: dict[str, set[str | int]] = {}
    base_ids: dict[str, set[str]] = {}

    def add_aliases(reference: str, evidence: str | int, columns: Mapping[str, str]) -> None:
        label = columns.get(reference, reference)
        for name in (reference, label, *(key for key, value in columns.items() if value == label)):
            aliases.setdefault(name, set()).add(evidence)

    for name in (*_DISCLOSURE_COLUMNS, "as_of_date"):
        add_aliases(name, name, {})
    for columns, disclosure_refs in right_profiles:
        for column, label in columns.items():
            if _COLUMN_ID.fullmatch(column):
                if column in disclosure_refs:
                    base_ids.setdefault(column, set()).add("published_at")
                elif label in {"company_id", "period_end"}:
                    base_ids.setdefault(column, set()).add(label)
        for name in disclosure_refs:
            if not _COLUMN_ID.fullmatch(name):
                add_aliases(name, "published_at", {})
    if alignment is not None:
        add_aliases(alignment.left_time, "as_of_date", left_labels)
        for index, (left_key, right_key) in enumerate(zip(alignment.left_keys, alignment.right_keys)):
            add_aliases(left_key, index, left_labels)
            for columns, _ in right_profiles:
                add_aliases(right_key, index, columns)

    visible = []
    for field in fields:
        names = (field.field.casefold(), field.source_field.casefold())
        column_ids = [name for name in names if _COLUMN_ID.fullmatch(name)]
        named = set().union(*(aliases.get(name, set()) for name in names if name not in column_ids))
        positional = set().union(*(aliases.get(name, set()) for name in column_ids))
        base_positional = set().union(*(base_ids.get(name, set()) for name in column_ids))
        # A semantic label disambiguates a reused ID when both refer to the same evidence.
        references = (named & (positional | base_positional)) or (named | (positional or base_positional))
        visible.extend((field.field, reference) for reference in sorted(references, key=str))
    if not visible:
        return
    matched = {
        tuple(keys[reference] if isinstance(reference, int) else _disclosure_key(reference, entry[reference])
              for _, reference in visible)
        for entry, keys in zip(entries, key_values)
    }
    for row in rows:
        observed = tuple(
            str(row[column]) if isinstance(reference, int) else _disclosure_key(reference, str(row[column]))
            for column, reference in visible
        )
        if None in observed or observed not in matched:
            raise VerificationError("INVARIANT_VIOLATION", "A published company row lacks verified disclosure evidence")


def _audit_disclosures(
    entries: list[dict], validated: ValidatedPythonIntent, table: dict | None, chart: dict | None,
    records: Sequence[DatasetRecord], open_source: Callable, audit_xlsx_source: Callable,
    check_budget: Callable[[], None] | None, profiles: Mapping[str, ProfileOut],
) -> None:
    if not entries:
        raise VerificationError("INVARIANT_VIOLATION", "Published alignment requires a disclosure audit")
    alignment = validated.basis_card.alignment
    overridden = (
        alignment is not None and alignment.mode == "asof_backward" and alignment.right_time == "period_end"
        and alignment.period_end_override_id is not None
    )
    tolerance = alignment.tolerance_calendar_days if alignment is not None else None
    required = {*_DISCLOSURE_COLUMNS, "as_of_date", "source_row_index"}
    for entry in entries:
        if (
            not required <= entry.keys() <= required | {"left_key_values"}
            or type(entry["source_row_index"]) is not int
            or not 1 <= entry["source_row_index"] <= MAX_ROWS
            or not isinstance(entry["company_id"], str)
            or not entry["company_id"]
        ):
            raise VerificationError("INVARIANT_VIOLATION", "A disclosure audit entry has invalid fields")
        try:
            period_end, published_at, cutoff = (_disclosure_instant(entry[key]) for key in _DISCLOSURE_DATES)
        except (OverflowError, ValueError) as exc:
            raise VerificationError("INVARIANT_VIOLATION", "A disclosure audit date is invalid") from exc
        if alignment is not None and alignment.mode == "exact":
            if cutoff != published_at:
                raise VerificationError(
                    "INVARIANT_VIOLATION", "Exact alignment requires published_at to equal as_of_date",
                )
        else:
            matched_at = period_end if overridden else published_at
            days = (cutoff.date() - matched_at.date()).days
            if cutoff < matched_at or (tolerance is not None and days > tolerance):
                raise VerificationError("INVARIANT_VIOLATION", "A disclosure falls outside the approved time window")
    if any(record.dataset_id not in profiles for record in records):
        raise VerificationError("INFRA_ERROR", "Disclosure auditing requires frozen dataset profiles")
    profile_columns = {
        record.dataset_id: {
            column.id: column.label.strip().casefold() for column in profiles[record.dataset_id].columns
        }
        for record in records
    }
    labels = {
        dataset_id: {**{label: label for label in columns.values()}, **columns}
        for dataset_id, columns in profile_columns.items()
    }
    disclosure_refs = {}
    for record in records:
        dataset_id = record.dataset_id
        columns = profile_columns[dataset_id]
        if record.published_at_column is not None and is_period_end_label(columns.get(record.published_at_column)):
            raise VerificationError("INVARIANT_VIOLATION", "Disclosure date column cannot be period_end")
        disclosure_id = resolve_disclosure_column(profiles[dataset_id].columns, record.published_at_column)
        if disclosure_id is None or disclosure_id not in columns:
            continue
        label = columns[disclosure_id]
        if is_period_end_label(label):
            continue
        references = {disclosure_id}
        if label not in columns and list(columns.values()).count(label) == 1:
            references.add(label)
        disclosure_refs[dataset_id] = frozenset(references)
    financial_ids = {
        dataset_id for dataset_id in disclosure_refs if "period_end" in labels[dataset_id]
    }
    if len(records) == 1 and not financial_ids:
        raise VerificationError("INVARIANT_VIOLATION", "Disclosure auditing requires a frozen financial dataset")
    left_keys = alignment.left_keys if alignment is not None else ["company_id"]
    left_time = alignment.left_time if alignment is not None else "as_of_date"
    left_fields = [*left_keys, left_time]
    candidates = [
        record for record in records if all(field in labels[record.dataset_id] for field in left_fields)
    ]
    observations = [record for record in candidates if record.dataset_id not in financial_ids]
    candidates = observations or candidates
    if len(candidates) != 1 and len(records) != 1:
        raise VerificationError("INVARIANT_VIOLATION", "The frozen left observation dataset could not be identified")
    left_record = candidates[0] if candidates else None
    left_id = left_record.dataset_id if left_record is not None else None
    right_records = [
        record for record in records
        if record.dataset_id in financial_ids and (len(records) == 1 or record.dataset_id != left_id)
    ]
    if not right_records:
        raise VerificationError(
            "INVARIANT_VIOLATION",
            "Disclosure auditing requires a frozen right financial dataset distinct from the left observation dataset",
        )
    if alignment is not None and not overridden:
        right_records = [
            record for record in right_records if alignment.right_time in disclosure_refs[record.dataset_id]
        ]
        if not right_records:
            raise VerificationError(
                "INVARIANT_VIOLATION", "Financial alignment must use the frozen disclosure date column",
            )
    right_keys = alignment.right_keys if alignment is not None else ["company_id"]
    right_labels = {
        record.dataset_id: tuple(labels[record.dataset_id][key] for key in right_keys)
        for record in right_records
        if all(key in labels[record.dataset_id] for key in right_keys)
    }
    if not right_labels:
        raise VerificationError("INVARIANT_VIOLATION", "The frozen right alignment keys could not be identified")
    semantic_right_keys = [
        tuple(
            "published_at" if key in disclosure_refs[dataset_id] else label if label != "published_at" else None
            for key, label in zip(right_keys, names)
        )
        for dataset_id, names in right_labels.items()
    ]
    known_keys = [
        next(iter(names)) if len(names) == 1 and names.issubset(_DISCLOSURE_COLUMNS) else None
        for names in map(set, zip(*semantic_right_keys))
    ]
    key_values = []
    for entry in entries:
        keys = entry.get("left_key_values")
        if keys is None:
            keys = [entry.get(name) for name in known_keys]
        if (
            not isinstance(keys, list) or len(keys) != len(right_keys)
            or any(not isinstance(key, str) or not key for key in keys)
            or any(
                name is not None and _disclosure_key(name, key) != _disclosure_key(name, entry[name])
                for name, key in zip(known_keys, keys)
            )
        ):
            raise VerificationError("INVARIANT_VIOLATION", "A disclosure audit entry has invalid left keys")
        key_values.append(tuple(keys))

    _audit_observation_dates(
        entries, key_values, validated, left_record, left_fields,
        disclosure_refs[records[0].dataset_id] if len(records) == 1 else frozenset(),
        open_source, audit_xlsx_source, check_budget,
    )
    remaining = set(range(len(entries)))
    for record in right_records:
        if not remaining:
            break
        resolved = right_labels.get(record.dataset_id)
        if resolved is None:
            continue
        fields = _financial_key_fields(
            right_keys, resolved, profile_columns[record.dataset_id], disclosure_refs[record.dataset_id],
        )
        if fields is None:
            continue
        remaining.difference_update(_match_financial_disclosures(
            record, entries, key_values, remaining, fields,
            open_source, audit_xlsx_source, check_budget,
        ))
    if remaining:
        raise VerificationError("INVARIANT_VIOLATION", "A disclosure audit row disagrees with the frozen input")
    if table is not None or chart is not None:
        fields = validated.intent.result.fields
        if chart is not None:
            fields = [field for field in fields if field.field in {chart["x"], chart["y"]}]
        _audit_published_disclosures(
            table["rows"] if table is not None else chart["points"], fields, entries, key_values,
            alignment, labels[left_id] if left_id is not None else {},
            [(labels[dataset_id], disclosure_refs[dataset_id]) for dataset_id in right_labels],
        )


def _sum_is_one(values: Sequence[Decimal]) -> bool:
    with localcontext() as context:
        digits = max((value.adjusted() for value in values), default=0)
        exponent = min((value.as_tuple().exponent for value in values), default=0)
        context.prec = max(16, digits - exponent + 8)
        return abs(sum(values, Decimal(0)) - Decimal(1)) <= Decimal("1e-6")


def _audit_python_invariants(
    validated: ValidatedPythonIntent, *, scalar: dict | None, table: dict | None, chart: dict | None,
    disclosures: list[dict], records: Sequence[DatasetRecord], open_source: Callable,
    check_budget: Callable[[], None] | None, audit_xlsx_source: Callable, profiles: Mapping[str, ProfileOut],
) -> None:
    spec = validated.intent.result
    if scalar is not None:
        rows = [{name: entry["value"] for name, entry in scalar.items()}]
    elif table is not None:
        rows = table["rows"]
    else:
        rows = chart["points"]
    names = [field.field for field in spec.fields if field.type in _NUMERIC_FIELD_TYPES]
    numbers = {name: [Decimal(str(row[name])) for row in rows if row.get(name) is not None] for name in names}
    array_series = []
    for field in spec.fields:
        if field.type != "array":
            continue
        for row in rows:
            values = [Decimal(str(item)) for item in row.get(field.field) or () if type(item) in {int, float}]
            if values:
                array_series.append(values)
    numeric_cells = [value for column in numbers.values() for value in column]
    all_numbers = numeric_cells + [value for values in array_series for value in values]
    if chart is not None:
        series = [numbers[chart["y"]]]
    elif table is not None:
        series = [numbers[name] for name in names if name not in spec.key_columns]
    else:
        series = [numeric_cells] if numeric_cells else []
    series.extend(array_series)

    for name in validated.invariants:
        if check_budget is not None:
            check_budget()
        if name == "row_keys_in_source":
            _audit_source_keys(spec, table, records, open_source, audit_xlsx_source, check_budget, profiles)
        elif name == "published_at_alignment":
            _audit_disclosures(
                disclosures, validated, table, chart, records, open_source, audit_xlsx_source, check_budget, profiles,
            )
        else:
            if name in {"finite_numbers", "non_negative", "bounded_0_1", "bounded_neg1_1"} and not all_numbers:
                raise VerificationError("INVARIANT_VIOLATION", f"No numeric values available to verify {name}")
            if name == "finite_numbers":
                valid = all(value.is_finite() for value in all_numbers)
            elif name == "non_negative":
                valid = all(value >= 0 for value in all_numbers)
            elif name == "bounded_0_1":
                valid = all(0 <= value <= 1 for value in all_numbers)
            elif name == "bounded_neg1_1":
                valid = all(-1 <= value <= 1 for value in all_numbers)
            elif name == "monotonic_non_decreasing":
                sequences = array_series if scalar is not None else series
                valid = bool(sequences) and all(sequences) and all(
                    before <= after for values in sequences for before, after in zip(values, values[1:])
                )
            elif name == "sum_equals_one":
                if table is not None and table["truncated"]:
                    raise VerificationError(
                        "INVARIANT_VIOLATION", "sum_equals_one cannot be verified on a truncated table preview",
                    )
                valid = bool(series) and all(bool(values) and _sum_is_one(values) for values in series)
            else:
                valid = False
            if not valid:
                raise VerificationError("INVARIANT_VIOLATION", f"Published values fail {name}")


def _render_verified_chart(
    plot: dict, *, render_chart: Callable[[dict], bytes] | None, executor: SandboxExecutor | None,
    image_id: str | None, session_id: str, deadline_monotonic: float | None,
    on_audit_container: Callable[[RunResult], None] | None,
) -> CollectedOutput:
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        raise VerificationError("BUDGET_EXHAUSTED", "Run budget exhausted during trusted chart rendering")
    if render_chart is not None:
        png = render_chart(plot)
    else:
        if executor is None or not image_id:
            raise VerificationError("INFRA_ERROR", "Trusted chart rendering requires a sandbox executor")
        try:
            result = executor.run_container(
                {"mode": "render_chart", "plot_data": plot}, image_id=image_id, session_id=session_id,
                deadline_monotonic=deadline_monotonic,
            )
        except SandboxInfraError as exc:
            raise VerificationError(exc.code, "Trusted chart rendering failed") from exc
        if on_audit_container is not None and result.container_id is not None:
            on_audit_container(result)
        if result.error_code is not None or result.exit_code != 0 or result.outputs.keys() != {"chart.png"}:
            code = "TIMEOUT" if result.error_code == "TIMEOUT" else "INFRA_ERROR"
            raise VerificationError(code, "Trusted chart rendering failed")
        png = result.outputs["chart.png"].data
    try:
        _verify_png(png, deadline_monotonic)
    except TimeoutError as exc:
        raise VerificationError("BUDGET_EXHAUSTED", "Run budget exhausted during trusted chart verification") from exc
    except (AttributeError, OutputRejected) as exc:
        raise VerificationError("INFRA_ERROR", "Trusted chart renderer returned an invalid PNG") from exc
    return CollectedOutput(png, _sha256(png))


def _audit_frozen_disclosure_bindings(
    frozen: Sequence[tuple[Dataset, int]], profiles: Mapping[str, ProfileOut] | None,
) -> None:
    for dataset, _ in frozen:
        if dataset.published_at_column is None:
            continue
        if profiles is None or dataset.id not in profiles:
            raise VerificationError("INVARIANT_VIOLATION", "Frozen disclosure date binding requires dataset profile")
        try:
            validate_published_at_column_override(
                dataset.published_at_column,
                [column.model_dump() for column in profiles[dataset.id].columns],
                dataset.text_columns,
            )
        except ProfileInputError as exc:
            raise VerificationError("INVARIANT_VIOLATION", str(exc)) from exc


def verify_and_publish_python(
    run_outcome: PythonRunOutcome,
    *,
    validated: ValidatedPythonIntent,
    dataset_records: Sequence[DatasetRecord],
    dataset_bytes: Mapping[str, bytes] | None = None,
    inputs_root: Path | None = None,
    published_root: Path,
    store: RunStore,
    attempt_logs: Sequence[dict[str, object]] = (),
    check_budget: Callable[[], None] | None = None,
    executor: SandboxExecutor | None = None,
    image_id: str | None = None,
    deadline_monotonic: float | None = None,
    on_audit_container: Callable[[RunResult], None] | None = None,
    profiles: Mapping[str, ProfileOut] | None = None,
    render_chart: Callable[[dict], bytes] | None = None,
    commit_publication: bool = True,
    rag_sources: Sequence[str] | None = None,
) -> VerifiedBundle:
    run_id = run_outcome.run_id
    try:
        run = store.get_run(run_id)
    except sqlite3.Error as exc:
        raise VerificationError("INFRA_ERROR", "Could not read the current sandbox attempt") from exc
    if run is None or run["status"] != "RUNNING" or run["attempt"] != run_outcome.attempt:
        raise VerificationError("INFRA_ERROR", "Publication requires the current running sandbox attempt")
    with _publication(
        run_id, published_root, store, check_budget, expected_attempt=run_outcome.attempt,
        commit_publication=commit_publication,
    ) as (destination, prepare):
        if (
            _sha256(_canonical_json(validated.intent.model_dump(mode="json"))) != validated.plan_sha256
            or run_outcome.plan_sha256 != validated.plan_sha256
            or validated.intent.basis_card != validated.basis_card
            or tuple(validated.intent.invariants) != validated.invariants
        ):
            raise VerificationError("INVARIANT_VIOLATION", "The executed Python intent changed before verification")
        frozen = _frozen_datasets(run_outcome, validated, dataset_records)
        _audit_frozen_disclosure_bindings(frozen, profiles)
        engine_digest = run_outcome.image_digest.removeprefix("sha256:")
        if (
            re.fullmatch(r"[0-9a-f]{64}", engine_digest) is None
            or re.fullmatch(r"[0-9a-f]{64}", run_outcome.code_sha256) is None
            or run_outcome.code_id != f"code_{run_outcome.code_sha256[:16]}"
            or run_outcome.exit_code != 0
        ):
            raise VerificationError("INFRA_ERROR", "The trusted Python execution identity is invalid")
        if check_budget is not None:
            check_budget()

        spec, outputs = validated.intent.result, run_outcome.outputs
        expected = (_ARTIFACT_FILES[spec.kind] - {"chart.png"}) | {"result.json"}
        if outputs.keys() - expected:
            raise VerificationError("SCHEMA_INVALID", "The sandbox produced unexpected result files")
        if expected - outputs.keys():
            raise VerificationError("MISSING_OUTPUT", "A required Python result file is missing")
        if any(_sha256(item.data) != item.sha256 for item in outputs.values()):
            raise VerificationError("INVARIANT_VIOLATION", "A collected file failed its hash check")
        outputs = dict(outputs)

        candidate = _read_json(outputs["result.json"], "result.json")
        summary = candidate.get("output")
        if (
            candidate.keys() - {"output", "disclosure_audit"}
            or not isinstance(summary, dict)
            or summary.get("kind") != spec.kind
            or summary.get("status") != "ok"
        ):
            raise VerificationError("SCHEMA_INVALID", "The Python result does not match the output intent")
        check_disclosure = "published_at_alignment" in validated.invariants
        disclosures = candidate.get("disclosure_audit", [])
        if not isinstance(disclosures, list) or any(not isinstance(entry, dict) for entry in disclosures):
            code = "INVARIANT_VIOLATION" if check_disclosure else "SCHEMA_INVALID"
            raise VerificationError(code, "The disclosure audit must be a list of objects")

        artifact_ids = {"result": "manifest.json", "replay": "replay.json"}

        def artifact(name: str, artifact_id: str, media_type: str = "application/json", **details) -> ArtifactRecord:
            collected = outputs[name]
            artifact_ids[artifact_id] = name
            return ArtifactRecord(
                id=artifact_id, sha256=collected.sha256, bytes=len(collected.data),
                media_type=media_type, source_step_id=spec.source, **details,
            )

        scalar = table = chart = None
        facts, tables, charts = [], [], []
        if spec.kind == "scalar":
            scalar, facts = _audit_python_scalar(spec, summary, validated.plan_sha256)
        elif spec.kind == "table":
            table = _read_table(spec, summary, outputs["table.json"])
            _check_table_size(table)
            fields = {field.field: field for field in spec.fields}
            _audit_rows(table["rows"], fields, spec.key_columns, spec)
            table["table_sha256"] = _sha256(_canonical_json(table["rows"]))
            tables.append(artifact("table.json", "table"))
        else:
            chart = _audit_plot_data(spec, summary, outputs["plot-data.json"])
            tables.append(artifact("plot-data.json", "plot_data"))

        def open_source(record: DatasetRecord):
            return _open_audit_source(
                record, dataset_bytes=dataset_bytes, inputs_root=inputs_root,
                store=store, session_id=run["session_id"],
            )

        def audit_xlsx_source(record: DatasetRecord, request: dict, target_count: int) -> list[int]:
            if executor is None or not image_id:
                raise VerificationError("INFRA_ERROR", "Excel source auditing requires a trusted sandbox executor")
            raw = _frozen_audit_bytes(
                record, dataset_bytes=dataset_bytes, inputs_root=inputs_root,
                store=store, session_id=run["session_id"],
            )
            return _run_xlsx_audit(
                executor, image_id, record, raw, run["session_id"], deadline_monotonic, request, target_count,
                on_audit_container,
            )

        resolved_profiles: dict[str, ProfileOut] = dict(profiles) if profiles else {}
        for record in dataset_records:
            if record.dataset_id in resolved_profiles:
                continue
            cached = store.get_cached_profile(
                record.sha256, sheet=record.sheet, parser_profile_id=record.parser_profile_id,
                profile_version=profile_cache_version(record.header_row, record.text_columns),
            )
            if cached is not None:
                with suppress(ValidationError):
                    resolved_profiles[record.dataset_id] = ProfileOut.model_validate_json(cached)

        _audit_python_invariants(
            validated, scalar=scalar, table=table, chart=chart, disclosures=disclosures,
            records=dataset_records, open_source=open_source, check_budget=check_budget,
            audit_xlsx_source=audit_xlsx_source, profiles=resolved_profiles,
        )
        if chart is not None:
            outputs["chart.png"] = png = _render_verified_chart(
                chart, render_chart=render_chart, executor=executor, image_id=image_id,
                session_id=run["session_id"], deadline_monotonic=deadline_monotonic,
                on_audit_container=on_audit_container,
            )
            chart = _chart_evidence(chart, png, run_id)
            charts.append(artifact(
                "chart.png", "chart", "image/png", source_table_id="plot_data", chart_spec=spec.chart,
            ))
        manifest = ResultManifest(
            schema_version="rfc_0_2", run_id=run_id,
            dataset_hashes=[dataset.sha256 for dataset, _ in frozen],
            plan_sha256=validated.plan_sha256, engine_digest=engine_digest,
            metrics=facts, tables=tables, charts=charts,
            warnings=validated.basis_card.warning_codes, verification_level="sandbox_audited",
            basis_card=_verified_basis_card(validated.basis_card, rag_sources), boundary=None,
        )
        files = {name: item.data for name, item in outputs.items() if name != "result.json"}
        files["manifest.json"] = _canonical_json(manifest.model_dump(mode="json"))
        hashes = {name: _sha256(content) for name, content in files.items()}
        replay = {
            "run_id": run_id,
            "schema_version": manifest.schema_version,
            "route": "python",
            "datasets": [
                dict(
                    dataset.model_dump(mode="json"), version=version,
                    header_row=dataset.header_row, text_columns=list(dataset.text_columns),
                )
                for dataset, version in frozen
            ],
            "dataset_hashes": manifest.dataset_hashes,
            "intent": validated.intent.model_dump(mode="json"),
            "plan_sha256": validated.plan_sha256,
            "code_sha256": run_outcome.code_sha256,
            "code_id": run_outcome.code_id,
            "invariants_checked": list(validated.invariants),
            **({"scalar_fields": scalar} if scalar is not None else {}),
            **({"disclosure_audit": disclosures} if check_disclosure else {}),
            "image_digest": run_outcome.image_digest,
            "engine_digest": engine_digest,
            "dependency_lock": {"image_digest": run_outcome.image_digest},
            "timezone": None,
            "random_seed": None,
            "sort": [key.model_dump(mode="json") for key in spec.order_by],
            "attempts": [*attempt_logs, {
                "attempt": run_outcome.attempt,
                "source": "python",
                "status": "succeeded",
                "container_id": run_outcome.container_id,
                "exit_code": run_outcome.exit_code,
                "elapsed_ms": run_outcome.elapsed_ms,
                "container_start_ms": run_outcome.container_start_ms,
                "exec_ms": run_outcome.exec_ms,
                "collect_ms": run_outcome.collect_ms,
                "cleanup_ms": run_outcome.cleanup_ms,
            }],
            "verification_level": manifest.verification_level,
            "artifact_hashes": hashes.copy(),
            "artifact_ids": artifact_ids,
        }
        files["replay.json"] = _canonical_json(replay)
        hashes["replay.json"] = _sha256(files["replay.json"])
        published = Published(
            result_id="result", result_sha256=hashes["manifest.json"],
            metric_ids=[fact.metric_id for fact in facts], table_ids=[record.id for record in tables],
            chart_ids=[record.id for record in charts], replay_id="replay", warning_codes=manifest.warnings,
            verification_level=manifest.verification_level, basis_card=manifest.basis_card,
        )
        return VerifiedBundle(
            run_id, manifest, published, destination, spec.kind, scalar, table, chart, replay, hashes["replay.json"],
            pending_artifacts=prepare(files, hashes),
            publication_attempt=run_outcome.attempt if not commit_publication else None,
        )
