"""Inspect a single authorized row from an immutable publication."""

import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import JsonValue, ValidationError

from agent_app.dsl.validator import _reachable_steps
from agent_app.runtime_core.dsl_engine import reachable_source_ids
from agent_app.schemas.common import Contract, IdStr, VerificationLevel
from agent_app.schemas.plan import BasisCard, Filter, Filters, PerItemFilter, PlanOut, PythonIntent
from agent_app.schemas.result import AnswerBlock, CompletedAnswer, EvidenceRef, Published, ResultManifest
from agent_app.storage.db import RunStore
from agent_app.synthesize.templates import _render_filter
from agent_app.verify.verifier import VerificationError, VerifiedBundle

from .schemas import DynamicTurnContext, PublishedArtifactPointer, RowFollowupRequest, RowKey, SessionSummary, TurnMemory

_EVIDENCE_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}")


class ReplayStepSummary(Contract):
    step_id: IdStr
    operation: IdStr


class ReplaySummary(Contract):
    route: Literal["dsl", "python"]
    source_step_id: IdStr
    steps: list[ReplayStepSummary]
    filters: Filters
    per_item_filters: list[PerItemFilter]


class RowEvidenceResult(Contract):
    answer: CompletedAnswer
    row_key: RowKey
    values: dict[IdStr, JsonValue]
    basis_card: BasisCard
    verification_level: VerificationLevel
    replay_summary: ReplaySummary
    evidence: list[EvidenceRef]
    container_triggered: Literal[False] = False
    model_call_count: Literal[0] = 0


def build_dynamic_turn_context(
    summary: SessionSummary,
    *,
    rag_excerpts: Sequence[dict[str, str]] = (),
    prior_plan: PlanOut | None = None,
    recent_turns: Sequence[TurnMemory | dict] = (),
    user_preferences: Mapping[str, object] | None = None,
) -> DynamicTurnContext:
    payload = summary.model_dump(mode="json") | {
        "rag_excerpts": list(rag_excerpts), "prior_plan": prior_plan, "recent_turns": list(recent_turns),
    }
    if user_preferences:
        payload["user_preferences"] = dict(user_preferences)
    return DynamicTurnContext.model_validate(payload)


def summarize_turn_plan(plan: PlanOut | PythonIntent, labels: Mapping[str, Mapping[str, str]]) -> str:
    steps = {step.id: step for step in _reachable_steps(plan)} if isinstance(plan, PlanOut) else {}

    def label(source: str, column_id: str) -> str:
        step = steps.get(source)
        if step is None:
            return labels.get(source, {}).get(column_id, column_id)
        if step.op == "align" and column_id.startswith("right__"):
            return label(step.inputs[1], column_id.removeprefix("right__"))
        return label(step.inputs[0], column_id)

    def condition(source: str, predicate: Filter) -> str:
        column_id = predicate.column_id
        return label(source, column_id) + _render_filter(predicate).removeprefix(column_id)

    result = plan.result
    source = result.source
    if isinstance(plan, PythonIntent) and len(labels) == 1:
        source = next(iter(labels))
    if result.chart is not None:
        chart = result.chart
        axes = f"x={label(source, chart.x)}"
        if chart.y is not None:
            axes += f", y={label(source, chart.y)}"
        parts = [f"chart({chart.kind} {axes})"]
    else:
        fields = []
        for field in result.fields:
            name = label(source, field.source_field)
            fields.append(field.field if name == field.source_field else name)
        names = ", ".join(fields)
        parts = [f"table(cols={names})" if result.kind == "table" else f"{result.kind}({names})"]

    groups, filters, aggregates = [], [], []
    for step in steps.values():
        step_source = step.inputs[0]
        groups.extend(label(step_source, column_id) for column_id in step.options.group_by or ())
        filters.extend(condition(step_source, predicate) for predicate in step.options.filters or ())
        for item in step.options.aggregations or ():
            column = label(step_source, item.column) if item.column is not None else "rows"
            aggregates.append(f"{item.output}={item.reducer}({column})")
            filters.extend(f"{item.output}: {condition(step_source, predicate)}" for predicate in item.filters)
    if isinstance(plan, PythonIntent):
        filters.extend(condition(source, predicate) for predicate in plan.basis_card.filters)
        for item in plan.basis_card.per_item_filters or ():
            filters.extend(f"{item.output}: {condition(source, predicate)}" for predicate in item.filters)
    for name, items in (("group_by", groups), ("filters", filters), ("aggregations", aggregates)):
        if items:
            parts.append(f"{name}=" + ", ".join(dict.fromkeys(items)))
    return "; ".join(parts)


def build_published_artifact_pointer(bundle: VerifiedBundle) -> PublishedArtifactPointer:
    published = bundle.published
    key_columns: list[str] = []
    field_names: list[str] = []
    row_count = 0
    if bundle.table_data is not None:
        key_columns = bundle.table_data["key_columns"]
        field_names = list(bundle.table_data["columns"])
        row_count = bundle.table_data["total_rows"]
    elif bundle.chart_data is not None:
        chart = bundle.chart_data
        replay = bundle.replay_manifest
        result = (replay.get("plan") or replay["intent"])["result"]
        key_columns = result["key_columns"] or ([chart["x"]] if "plan" in replay else [])
        field_names = [chart["x"], chart["y"]]
        row_count = len(chart["points"])
    elif bundle.scalar_fields:
        field_names = list(bundle.scalar_fields)
        row_count = 1
    return PublishedArtifactPointer(
        run_id=bundle.run_id,
        result_id=published.result_id,
        result_sha256=published.result_sha256,
        output_kind=bundle.output_kind,
        verification_level=published.verification_level,
        metric_ids=published.metric_ids,
        table_ids=published.table_ids,
        chart_ids=published.chart_ids,
        key_columns=key_columns,
        field_names=field_names,
        row_count=row_count,
        basis_card=published.basis_card,
    )


def _read_verified(run: sqlite3.Row, artifact: sqlite3.Row) -> bytes:
    expected_size = artifact["size_bytes"]
    path = Path(artifact["path"])
    name = artifact["name"]
    published_dir = run["published_dir"]
    try:
        resolved = path.resolve()
        if not published_dir or path.name != name or resolved != Path(published_dir).absolute() / name:
            raise VerificationError("INVARIANT_VIOLATION", "Artifact is outside its publication directory")
        if not resolved.is_file():
            raise VerificationError("INVARIANT_VIOLATION", "A registered publication file is unavailable")
        with resolved.open("rb") as stream:
            data = stream.read(expected_size + 1)
    except OSError as exc:
        raise VerificationError("INVARIANT_VIOLATION", "A registered publication file is unavailable") from exc
    if len(data) != expected_size or sha256(data).hexdigest() != artifact["sha256"]:
        raise VerificationError("INVARIANT_VIOLATION", "A published artifact failed its SHA-256 check")
    return data


def _json_object(data: bytes) -> dict:
    try:
        value = json.loads(data)
    except (ValueError, UnicodeError) as exc:
        raise VerificationError("SCHEMA_INVALID", "A published artifact is invalid JSON") from exc
    if not isinstance(value, dict):
        raise VerificationError("SCHEMA_INVALID", "A published artifact must be a JSON object")
    return value


def _canonical_key(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _evidence_entry_id(raw_key: RowKey) -> str:
    if isinstance(raw_key, str) and _EVIDENCE_ID.fullmatch(raw_key):
        return raw_key
    if isinstance(raw_key, tuple) and len(raw_key) == 1:
        only_value = raw_key[0]
        if isinstance(only_value, str) and _EVIDENCE_ID.fullmatch(only_value):
            return only_value
    # EvidenceRef entry IDs are constrained to IdStr in RFC v0.2.
    return "r" + sha256(_canonical_key(raw_key).encode("utf-8")).hexdigest()[:63]


def _select_row(rows: list[dict], key_columns: list[str], key: RowKey) -> tuple[dict, str]:
    if key_columns:
        encoded_key = _canonical_key((key,) if isinstance(key, str) else key)
        matches = [
            row for row in rows
            if all(column in row for column in key_columns)
            and _canonical_key(tuple(row[column] for column in key_columns)) == encoded_key
        ]
    else:
        matches = [row for row in rows if isinstance(key, str) and row.get("row_key") == key]
    if len(matches) != 1:
        raise LookupError("The published row key is ambiguous" if matches else "The published row key was not found")
    row = matches[0]
    matched_key = tuple(row[column] for column in key_columns) if key_columns else row["row_key"]
    return row, _evidence_entry_id(matched_key)


def _bounded_fragments(fragments: Sequence[str], limit: int) -> str:
    summary = "，".join(fragments)
    if len(summary) <= limit:
        return summary
    parts: list[str] = []
    remaining = limit - len("…（完整口径见口径卡）")
    for fragment in fragments:
        if len(fragment) > remaining:
            break
        parts.append(fragment)
        remaining -= len(fragment) + 1
    return "，".join(parts) + "…（完整口径见口径卡）"


def _render_basis(basis: BasisCard) -> str:
    filters = [_render_filter(rule) for rule in basis.filters]
    for item in basis.per_item_filters or []:
        filters.extend(f"{item.output} 应用 {_render_filter(rule)}" for rule in item.filters)
    parts = [f"筛选条件 {_bounded_fragments(filters, 240) or '无'}"]
    if basis.deduplication is not None:
        parts.append(f"去重键 {'、'.join(basis.deduplication.keys)}")
    if (alignment := basis.alignment) is not None:
        parts.append(f"{alignment.mode} 对齐 {alignment.left_time} 与 {alignment.right_time}")
    if basis.denominator is not None:
        parts.append(f"分母 {basis.denominator}")
    if basis.annualization_k is not None:
        parts.append(f"年化期数 {basis.annualization_k}")
    parts.extend(basis.warning_codes)
    return _bounded_fragments(parts, 540) + "。"


def _render_answer(
    values: dict[str, JsonValue],
    units: dict[str, str],
    decimal_columns: set[str],
    evidence: list[EvidenceRef],
    published: Published,
    replay_summary: ReplaySummary,
    replay_sha256: str,
) -> CompletedAnswer:
    run_id = evidence[0].run_id
    basis_text = (
        f"来源运行 {run_id}，验证级别 {published.verification_level}。"
        f"已确认口径。{_render_basis(published.basis_card)}"
    )
    if published.verification_level == "sandbox_audited":
        basis_text += "结果通过沙箱隔离、结构、类型、单位和已声明不变量检查，公式与数值未经独立复算。"
    basis_block = AnswerBlock(
        claim_id="basis",
        text=basis_text,
        evidence=[
            EvidenceRef(
                run_id=run_id, artifact_id=published.result_id,
                artifact_sha256=published.result_sha256, entry_id="basis",
            ),
            EvidenceRef(
                run_id=run_id, artifact_id=published.replay_id, artifact_sha256=replay_sha256,
                entry_id="plan" if replay_summary.route == "dsl" else "intent",
            ),
        ],
    )
    lines = []
    for name, value in values.items():
        if value is None:
            rendered = "空值"
        else:
            rendered = value if name in decimal_columns and isinstance(value, str) else _canonical_key(value)
            if unit := units.get(name):
                rendered = f"{rendered} {unit}"
        lines.append(f"{name} 为 {rendered if len(rendered) <= 170 else '完整值见表格证据'}。")
    row_blocks = [
        AnswerBlock(claim_id=f"row_values_{offset // 3 + 1}",
                    text=" ".join(lines[offset:offset + 3]), evidence=evidence[offset:offset + 3])
        for offset in range(0, len(lines), 3)
    ]
    return CompletedAnswer(status="completed", blocks=[basis_block, *row_blocks], published=published)


def inspect_published_row_evidence(
    store: RunStore,
    *,
    session_id: str,
    request: RowFollowupRequest,
) -> RowEvidenceResult:
    run = store.get_run_for_session(request.run_id, session_id)
    if run["status"] != "SUCCEEDED":
        raise LookupError("The source run has no published result")
    artifacts = {item["name"]: item for item in store.list_artifacts_for_session(request.run_id, session_id)}
    result_record = artifacts.get("manifest.json") or artifacts.get("result.json")
    replay_record = artifacts.get("replay.json")
    if result_record is None or replay_record is None:
        raise LookupError("The source run has no registered result and replay manifest")

    result_bytes = _read_verified(run, result_record)
    replay = _json_object(_read_verified(run, replay_record))
    artifact_ids = replay.get("artifact_ids", {})
    table_name = artifact_ids.get(request.artifact_id, f"{request.artifact_id}.json")
    table_artifact = artifacts.get(table_name)
    if table_artifact is None:
        raise LookupError("The requested table file is not registered")
    table_bytes = _read_verified(run, table_artifact)

    try:
        manifest = ResultManifest.model_validate_json(result_bytes)
    except ValidationError as exc:
        raise VerificationError("SCHEMA_INVALID", "The published result manifest is invalid") from exc
    if manifest.run_id != request.run_id or replay.get("run_id") != request.run_id:
        raise VerificationError("INVARIANT_VIOLATION", "The publication belongs to a different run")

    table_record = next((item for item in manifest.tables if item.id == request.artifact_id), None)
    if table_record is None:
        raise LookupError("The requested table is absent from the result manifest")
    if table_record.sha256 != table_artifact["sha256"] or table_record.bytes != table_artifact["size_bytes"]:
        raise VerificationError("INVARIANT_VIOLATION", "The published table disagrees with the result manifest")
    table = _json_object(table_bytes)

    basis = manifest.basis_card
    plan = replay.get("plan")
    if plan is not None:
        route, result_spec = "dsl", plan["result"]
        reachable = reachable_source_ids(plan)
        steps = [
            ReplayStepSummary(step_id=item["id"], operation=item["op"])
            for item in plan["steps"] if item["id"] in reachable
        ]
    else:
        route, result_spec = "python", replay["intent"]["result"]
        steps = []
    if table_record.id == "plot_data":
        rows, columns = table["points"], [table["x"], table["y"]]
        units = {table["y"]: table["unit"]} if table["unit"] is not None else {}
        key_columns = result_spec["key_columns"] or ([table["x"]] if route == "dsl" else [])
    else:
        rows, columns, key_columns = table["rows"], table["columns"], table["key_columns"]
        units = table["units"]
    row, entry_id = _select_row(rows, key_columns, request.row_key)
    if request.column_id is not None:
        if request.column_id not in columns:
            raise LookupError("The requested column is absent from the published table")
        columns = [request.column_id]
    values = {name: row[name] for name in columns}
    evidence = [
        EvidenceRef(
            run_id=request.run_id, artifact_id=table_record.id, artifact_sha256=table_record.sha256,
            entry_id=entry_id, column_id=name,
        )
        for name in values
    ]
    replay_summary = ReplaySummary(
        route=route, source_step_id=table_record.source_step_id, steps=steps,
        filters=basis.filters, per_item_filters=basis.per_item_filters or [],
    )
    published = Published(
        result_id="result", result_sha256=result_record["sha256"],
        metric_ids=[metric.metric_id for metric in manifest.metrics],
        table_ids=[table.id for table in manifest.tables], chart_ids=[chart.id for chart in manifest.charts],
        replay_id="replay", warning_codes=manifest.warnings,
        verification_level=manifest.verification_level, basis_card=basis,
    )
    decimal_columns = {field["field"] for field in result_spec["fields"] if field["type"] == "decimal"}
    return RowEvidenceResult(
        answer=_render_answer(values, units, decimal_columns, evidence, published, replay_summary, replay_record["sha256"]),
        row_key=request.row_key, values=values, basis_card=basis, verification_level=manifest.verification_level,
        replay_summary=replay_summary, evidence=evidence,
    )
