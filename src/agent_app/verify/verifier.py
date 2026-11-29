"""Audit the collected DSL result against the approved plan before publication."""

import hashlib
import json
import math
import re
import shutil
import sqlite3
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import ValidationError

from agent_app.dsl.validator import ValidatedPlan
from agent_app.runtime_core.dsl_engine import (
    DSL_ENGINE_VERSION, _is_row_preserving_post_aggregate, _match_coverage,
    reachable_source_ids, timestamp_sort_key,
)
from agent_app.runtime_core.metrics import METRIC_REGISTRY
from agent_app.runtime_core.tabular import MAX_ROWS, SUPPORTED_PARSER_PROFILES
from agent_app.sandbox.collector import CollectedOutput, OutputRejected, _parse_json, _verify_png
from agent_app.sandbox.dsl_runner import DslRunOutcome
from agent_app.schemas import (
    ArtifactRecord, BoundaryPair, Dataset, Kind, OutputSpec, Published, ResultField, ResultManifest, Step,
)
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord

_RUN_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_IMAGE_DIGEST = re.compile(r"sha256:([0-9a-f]{64})")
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


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
        and source.op in {"select", "sort", "metric", "period_shift"}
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
    if source_kind == "timestamp":
        try:
            return timestamp_sort_key(datetime.fromisoformat(value))
        except ValueError as exc:
            raise VerificationError("SCHEMA_INVALID", "A result timestamp is invalid") from exc
    return value


def _audit_rows(
    rows: list, fields: dict[str, ResultField], key_columns: Sequence[str], spec: OutputSpec,
    source_schema: dict[str, Kind],
) -> None:
    keys_seen = set()
    previous = None
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.keys() != fields.keys()
            or any(not _valid_cell(row[name], field) for name, field in fields.items())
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
            current.append(_comparable(row[field.field], field, source_schema[field.source_field]))
        if previous is not None:
            for before, after, sort_key in zip(previous, current, spec.order_by):
                if before == after:
                    continue
                if before is None or (after is not None and (before > after) == (sort_key.direction == "asc")):
                    raise VerificationError("INVARIANT_VIOLATION", "Result rows do not follow the declared order")
                break
        previous = current


def _audit_table(validated: ValidatedPlan, summary: dict, output: CollectedOutput) -> dict:
    spec = validated.plan.result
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
        or summary != {"kind": "table", "status": "ok", "total_rows": total, "truncated": truncated}
    ):
        raise VerificationError("SCHEMA_INVALID", "Table metadata does not match the output plan")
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
    if len(rows) != min(total, _ROW_LIMIT) or truncated != (total > _ROW_LIMIT):
        raise VerificationError("INVARIANT_VIOLATION", "Table row count or truncation is inconsistent")
    source_schema = validated.step_schemas[spec.source]
    _audit_rows(rows, fields, spec.key_columns, spec, source_schema)
    for field in spec.fields:
        if source_schema[field.source_field] == "date":
            for row in rows:
                if (value := row[field.field]) is not None:
                    _audit_temporal_value(value, "date", "table")
    _audit_metric_domains(validated, rows)
    return {**table, "table_sha256": _sha256(_canonical_json(rows))}


def _audit_chart(validated: ValidatedPlan, summary: dict, outputs: dict, run_id: str) -> dict:
    spec = validated.plan.result
    plot = _read_json(outputs["plot-data.json"], "plot-data.json")
    _verify_png(outputs["chart.png"].data, None)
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
    _audit_rows(points, plotted, spec.key_columns or [x.field], spec, validated.step_schemas[spec.source])
    if any(point[x.field] is None or point[y.field] is None for point in points):
        raise VerificationError("SCHEMA_INVALID", "A bar chart coordinate is null")
    return {
        **plot,
        "source_points_sha256": _sha256(_canonical_json(points)),
        "chart_sha256": outputs["chart.png"].sha256,
        "chart_rel_path": f"{run_id}/chart.png",
    }


def _frozen_datasets(
    outcome: DslRunOutcome, validated: ValidatedPlan, records: Sequence[DatasetRecord],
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
        "basis_card": validated.basis_card,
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


def verify_and_publish(
    run_outcome: DslRunOutcome,
    *,
    validated: ValidatedPlan,
    dataset_records: Sequence[DatasetRecord],
    published_root: Path,
    store: RunStore,
    check_budget: Callable[[], None] | None = None,
) -> VerifiedBundle:
    run_id = run_outcome.run_id
    if not _RUN_ID.fullmatch(run_id):
        raise VerificationError("INFRA_ERROR", "The run identity is invalid")
    root = Path(published_root).resolve()
    destination = root / run_id
    if _path_exists(destination):
        raise VerificationError("INFRA_ERROR", "This run already has an immutable publication")
    created = False
    attached = False
    try:
        if run_outcome.plan_sha256 != validated.plan_sha256:
            raise VerificationError("INVARIANT_VIOLATION", "Executed plan hash does not match the plan being published")
        outputs = run_outcome.outputs
        spec = validated.plan.result
        frozen = _frozen_datasets(run_outcome, validated, dataset_records)
        manifest, summary, step_audit = _audit_manifest(run_outcome, validated, frozen)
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
            chart = _audit_chart(validated, summary, outputs, run_id)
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
            "datasets": [dict(dataset.model_dump(mode="json"), version=version)
                         for dataset, version in frozen],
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
        bundle = VerifiedBundle(
            run_id, manifest, published, destination, effective_kind, scalar, table, chart, replay,
            hashes["replay.json"], manifest.boundary,
        )
        if _path_exists(destination):
            raise VerificationError("INFRA_ERROR", "This run already has an immutable publication")
        if check_budget is not None:
            check_budget()
        store.attach_publication(run_id, destination)
        attached = True
        _publish_files(root, destination, files, check_budget)
        created = True
        if check_budget is not None:
            check_budget()
        store.publish_run_artifacts(run_id, (
            (name, hashes[name], len(content), destination / name) for name, content in files.items()
        ))
        return bundle
    except Exception as exc:
        if isinstance(exc, VerificationError):
            error = exc
        elif isinstance(exc, (ValidationError, OutputRejected)):
            error = VerificationError("SCHEMA_INVALID", "Result artifacts failed schema validation")
        else:
            error = VerificationError("INFRA_ERROR", "Could not publish the audited result")
        try:
            try:
                if created or (attached and _path_exists(destination)):
                    with suppress(FileNotFoundError):
                        shutil.rmtree(destination)
            finally:
                dir_gone = not _path_exists(destination)
                if created or dir_gone:
                    store.update_run_outcome(run_id, "FAILED", error.code, error.hint, expected_status="RUNNING")
                    if attached and dir_gone:
                        store.clear_publication_dir(run_id)
        except (OSError, sqlite3.Error, RuntimeError, ValueError) as recovery_error:
            raise VerificationError("INFRA_ERROR", "Could not roll back the failed publication") from recovery_error
        if error is exc:
            raise
        raise error from exc
    except BaseException:
        with suppress(BaseException):
            error_code, error_hint = "INFRA_ERROR", "Publication was interrupted"
            if created or (attached and _path_exists(destination)):
                with suppress(OSError):
                    shutil.rmtree(destination)
            dir_gone = not _path_exists(destination)
            existing = store.get_run(run_id)
            if existing is not None and existing["status"] == "SUCCEEDED":
                if store.list_artifacts(run_id):
                    store.revoke_run_artifacts(run_id, error_code, error_hint)
                else:
                    store.update_run_outcome(run_id, "FAILED", error_code, error_hint, expected_status="SUCCEEDED")
                if dir_gone:
                    store.clear_publication_dir(run_id)
            elif existing is not None and existing["status"] == "RUNNING":
                if dir_gone:
                    store.update_run_outcome(run_id, "FAILED", error_code, error_hint, expected_status="RUNNING")
                    store.clear_publication_dir(run_id)
                else:
                    store.mark_runs_interrupted([run_id])
        raise
