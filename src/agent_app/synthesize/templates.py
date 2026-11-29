"""Render published evidence with fixed answer templates."""

import json
import re
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from itertools import islice
from pathlib import Path

from agent_app.runtime_core.dsl_engine import reachable_source_ids
from agent_app.schemas import (
    Answer, AnswerBlock, BoundaryAnswer, BoundaryDetails, BoundaryObservation, CompletedAnswer,
    EvidenceRef, Filter, OutputSpec, PlanOut, PythonIntent, ResultManifest, Step,
)
from agent_app.verify.verifier import VerificationError, VerifiedBundle

_OPERATORS = {
    "eq": "=", "ne": "≠", "lt": "<", "lte": "≤", "gt": ">", "gte": "≥",
    "is_null": "为空", "is_not_null": "非空", "in": "属于",
}


def _render_filter(predicate: Filter, source: str | None = None) -> str:
    column = f"{source}.{predicate.column_id}" if source is not None else predicate.column_id
    expression = f"{column} {_OPERATORS[predicate.operator]}"
    if predicate.value is not None:
        expression += " " + json.dumps(predicate.value, ensure_ascii=False)
    return expression


def _verified_file(path: Path, expected_sha256: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise VerificationError("INVARIANT_VIOLATION", "A published artifact failed its hash check")
    return data


def _shorten(text: str, limit: int, suffix: str = "…") -> str:
    return text if len(text) <= limit else text[:limit - len(suffix)] + suffix


def _basis_conditions(steps: list[Step], *, multiple_datasets: bool) -> str:
    filters, items = [], []
    filter_sources, item_sources = defaultdict(set), defaultdict(set)
    for step in steps:
        if step.op == "filter":
            source = step.inputs[0]
            for predicate in step.options.filters:
                filters.append((source, predicate))
                filter_sources[predicate.column_id].add(source)
        elif step.op == "aggregate":
            for item in step.options.aggregations:
                if item.filters:
                    items.append((step.id, item))
                    item_sources[item.output].add(step.id)
    predicates = [
        _render_filter(predicate, source if multiple_datasets or len(filter_sources[predicate.column_id]) > 1 else None)
        for source, predicate in filters
    ]
    for source, item in items:
        output = f"{source}.{item.output}" if len(item_sources[item.output]) > 1 else item.output
        predicates.extend(f"{output} 应用 {_render_filter(predicate)}" for predicate in item.filters)
    return "，".join(predicates) or "无"


def _basis_block(
    bundle: VerifiedBundle, manifest: ResultManifest, plan: PlanOut,
    reachable: set[str], step_audit: dict[str, dict],
) -> AnswerBlock:
    basis = manifest.basis_card
    steps = [step for step in plan.steps if step.id in reachable]
    groups = []
    for step in steps:
        if step.op == "aggregate":
            groups.append("、".join(step.options.group_by) or "全表汇总")
        elif step.op == "calendar_diff":
            groups.append("、".join(step.options.group_by))
        elif step.op == "clean":
            groups.append("、".join(step.options.cleaning.group_by))
        elif step.op == "metric" and step.options.group_by:
            groups.append("、".join(step.options.group_by))

    multiple_datasets = len(reachable) - len(steps) > 1
    conditions = _basis_conditions(steps, multiple_datasets=multiple_datasets)
    grouping = " → ".join(groups) or "无"
    condition_hint = "…（完整条件见口径卡）"
    group_hint = "…（完整分组见复现清单）"
    condition_limit = min(len(conditions), 400)
    group_limit = min(len(grouping), 230)
    denominator = ""
    if basis.denominator == "valid_non_null_rows":
        denominator = "。均值以有效非空行计数为分母"
    elif basis.denominator is not None:
        denominator = f"。分母为 {basis.denominator}"
    annualization = f"。年化期数 K = {basis.annualization_k}" if basis.annualization_k is not None else ""
    details = []
    if deduplication := basis.deduplication:
        keys = _shorten("、".join(deduplication.keys), 80)
        order = _shorten("、".join(f"{key.column_id} {key.direction}" for key in deduplication.order_by), 100)
        keep = "首行" if deduplication.keep == "first" else "末行"
        details.append(f"。去重键为 {keys}，按 {order} 保留{keep}")
    if alignment := basis.alignment:
        relation = ">=" if alignment.mode == "asof_backward" else "="
        tolerance = (
            f"（容差 {alignment.tolerance_calendar_days} 天）"
            if alignment.mode == "asof_backward" else ""
        )
        details.append(
            f"。对齐模式为 {alignment.mode}，时间列 "
            f"{alignment.left_time}{relation}{alignment.right_time}{tolerance}"
        )
        align_audit = next((entry for entry in step_audit.values() if entry["op"] == "align"), None)
        if align_audit is not None:
            details[-1] += (
                f"（匹配 {align_audit['matched_rows']}/{align_audit['total_left_rows']}，"
                f"未匹配 {align_audit['unmatched_rows']}，覆盖率 {align_audit['match_coverage']}）"
            )
    for step in steps:
        entry = step_audit.get(step.id)
        if entry is not None and step.op == "fillna":
            details.append(f"。填补影响 {entry['affected_rows']} 行")
        elif entry is not None and step.op == "clean":
            details.append(f"。剔除尖峰 {entry['removed_count']} 行")
    warnings = "。警告：" + "、".join(basis.warning_codes) if basis.warning_codes else ""
    prefix = f"验证级别 {manifest.verification_level}。筛选条件为 "
    group_label = "。分组为 "
    available = 798 - len(prefix + group_label + denominator + annualization + warnings)
    details_limit = available - min(condition_limit, 100) - min(group_limit, 60)
    rendered_details = _shorten("".join(details), details_limit)
    suffix = denominator + annualization + rendered_details + warnings + "。"
    available -= len(rendered_details)
    group_limit = min(group_limit, max(available - condition_limit, available // 2))
    condition_limit = min(condition_limit, available - group_limit)
    conditions = _shorten(conditions, condition_limit, condition_hint)
    grouping = _shorten(grouping, group_limit, group_hint)
    return AnswerBlock(
        claim_id="basis",
        text=f"{prefix}{conditions}{group_label}{grouping}{suffix}",
        evidence=[
            EvidenceRef(
                run_id=bundle.run_id, artifact_id=bundle.published.result_id,
                artifact_sha256=bundle.published.result_sha256, entry_id="basis",
            ),
            EvidenceRef(
                run_id=bundle.run_id, artifact_id=bundle.published.replay_id,
                artifact_sha256=bundle.replay_sha256, entry_id="plan",
            ),
        ],
    )


def _python_basis_block(bundle: VerifiedBundle, manifest: ResultManifest, replay: dict) -> AnswerBlock:
    basis = manifest.basis_card
    conditions = [_render_filter(predicate) for predicate in basis.filters]
    for item in basis.per_item_filters or ():
        conditions.extend(f"{item.output} 应用 {_render_filter(predicate)}" for predicate in item.filters)
    deduplication = "不适用"
    if rule := basis.deduplication:
        keys = "、".join(rule.keys)
        order = "、".join(f"{key.column_id} {key.direction}" for key in rule.order_by)
        deduplication = f"按 {keys} 去重，以 {order} 排序并保留" + ("首行" if rule.keep == "first" else "末行")
    alignment = "不适用"
    if rule := basis.alignment:
        keys = "、".join(f"{left} = {right}" for left, right in zip(rule.left_keys, rule.right_keys)) or "无"
        relation = ">=" if rule.mode == "asof_backward" else "="
        tolerance = f"，容差 {rule.tolerance_calendar_days} 天" if rule.tolerance_calendar_days is not None else ""
        alignment = f"{rule.mode} {rule.left_time} {relation} {rule.right_time}{tolerance}，连接键 {keys}"
    annualization = f"K = {basis.annualization_k}" if basis.annualization_k is not None else "不适用"
    warnings = sorted(basis.warning_codes, key=lambda code: code != "look_ahead_override")
    invariants = "、".join(replay["invariants_checked"])
    prefix = "验证级别 sandbox_audited。结果通过沙箱隔离、结构、类型、单位和已声明不变量检查，公式与数值未经独立复算。"
    suffix = f"已检不变量 {invariants}。"
    details = (
        ("筛选条件", "、".join(conditions) or "无", 120),
        ("去重", deduplication, 72),
        ("时点对齐", alignment, 150),
        ("分母", basis.denominator or "不适用", 128),
        ("年化期数", annualization, 16),
        ("警告", "、".join(warnings) or "无", 80),
    )
    available = 800 - len(prefix + suffix) - sum(len(label) + 2 for label, _, _ in details)
    values = [_shorten(value, min(limit, available // len(details))) for _, value, limit in details]
    # Give spare space to longer conditions and alignment descriptions.
    available -= sum(map(len, values))
    for index, (_, value, limit) in enumerate(details):
        size = min(len(value), limit, len(values[index]) + available)
        available -= size - len(values[index])
        values[index] = _shorten(value, size)
    return AnswerBlock(
        claim_id="basis",
        text=prefix + "".join(f"{label} {value}。" for (label, _, _), value in zip(details, values)) + suffix,
        evidence=[
            EvidenceRef(
                run_id=bundle.run_id, artifact_id=bundle.published.result_id,
                artifact_sha256=bundle.published.result_sha256, entry_id="basis",
            ),
            EvidenceRef(
                run_id=bundle.run_id, artifact_id=bundle.published.replay_id,
                artifact_sha256=bundle.replay_sha256, entry_id="intent",
            ),
        ],
    )


def _scalar_replay_text(name: str, value: object, field_count: int) -> str:
    if value is None:
        return f"{name} 不可用"
    rendered = json.dumps(value, ensure_ascii=False) if isinstance(value, (bool, list)) else value
    return _shorten(f"{name} 为 {rendered}", 800 // field_count - 1)


def _number_value(raw: str) -> int | float:
    as_float = float(raw)
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", raw) and Decimal(str(as_float)) != Decimal(raw):
        return int(raw)
    return as_float


def _scalar_blocks(
    bundle: VerifiedBundle, manifest: ResultManifest, spec: OutputSpec, replay: dict,
) -> list[AnswerBlock]:
    fields = iter(spec.fields)
    metrics = {fact.metric_id: fact for fact in manifest.metrics}
    chunk_size = (len(spec.fields) + 6) // 7
    blocks = []
    while group := list(islice(fields, chunk_size)):
        values, evidence = [], []
        for field in group:
            name = field.field
            fact = metrics.get(name)
            if fact is None:
                value = replay["scalar_fields"][name]["value"]
                values.append(_scalar_replay_text(name, value, len(group)))
                artifact_id, artifact_hash = bundle.published.replay_id, bundle.replay_sha256
            else:
                if fact.status == "unavailable":
                    values.append(f"{name} 不可用（原因：{fact.reason_code}）")
                else:
                    suffix = f" {field.unit}" if field.unit is not None else ""
                    values.append(f"{name} 为 {fact.canonical_value}{suffix}")
                artifact_id, artifact_hash = bundle.published.result_id, bundle.published.result_sha256
            evidence.append(EvidenceRef(
                run_id=bundle.run_id, artifact_id=artifact_id, artifact_sha256=artifact_hash, entry_id=name,
            ))
        blocks.append(AnswerBlock(
            claim_id=f"summary_{len(blocks) + 1}", text="，".join(values) + "。", evidence=evidence,
        ))
    return blocks


def _table_diagnostics(entry: dict, limit: int) -> str:
    reasons_by_field = defaultdict(dict)
    for cell in entry["unavailable_cells"]:
        reasons_by_field[cell["field"]][cell["reason_code"]] = None
    prefix, suffix = "部分指标不可用（", "）。"
    details = ""
    for field, reasons in reasons_by_field.items():
        separator = ("，" if details else "") + field + "："
        for reason in reasons:
            piece = separator + reason
            if len(prefix + details + piece + suffix) >= limit:
                return prefix + details + "…" + suffix
            details += piece
            separator = "、"
    return prefix + details + suffix


def _boundary_answer(
    bundle: VerifiedBundle, manifest: ResultManifest, plan: PlanOut, replay: dict,
) -> BoundaryAnswer:
    assert manifest.boundary is not None
    metrics = {fact.metric_id: fact for fact in manifest.metrics}
    observations = []
    for field in plan.result.fields:
        if field.type in {"string", "boolean"}:
            value = replay["scalar_fields"][field.field]["value"]
        else:
            raw = metrics[field.field].canonical_value
            if raw is None:
                value = None
            elif field.type == "integer":
                value = int(raw)
            elif field.type == "number":
                value = _number_value(raw)
            else:
                value = raw
        observations.append(BoundaryObservation(field=field.field, value=value, unit=field.unit))
    details_kwargs: dict[str, object] = {}
    if manifest.boundary.status == "empty":
        details_kwargs["matched_rows"] = 0
    if observations:
        details_kwargs["observed_fields"] = observations
    published = bundle.published.model_copy(update={
        "metric_ids": [fact.metric_id for fact in manifest.metrics],
        "table_ids": [record.id for record in manifest.tables],
        "chart_ids": [record.id for record in manifest.charts],
        "warning_codes": manifest.warnings,
        "verification_level": manifest.verification_level,
        "basis_card": manifest.basis_card,
    })
    return BoundaryAnswer(
        outcome=manifest.boundary,
        details=BoundaryDetails(**details_kwargs),
        published=published,
    )


def synthesize_answer(bundle: VerifiedBundle) -> Answer:
    directory = bundle.published_dir
    manifest = ResultManifest.model_validate_json(_verified_file(directory / "manifest.json", bundle.published.result_sha256))
    replay = json.loads(_verified_file(directory / "replay.json", bundle.replay_sha256))
    if replay.get("route") == "python":
        spec = PythonIntent.model_validate(replay["intent"]).result
        audit_entries = []
        blocks = [_python_basis_block(bundle, manifest, replay)]
    else:
        plan = PlanOut.model_validate(replay["plan"])
        if manifest.boundary is not None:
            return _boundary_answer(bundle, manifest, plan, replay)
        spec = plan.result
        reachable = reachable_source_ids(replay["plan"])
        audit_entries = replay.get("step_audit", [])
        step_audit = {
            entry["step_id"]: entry
            for entry in audit_entries
            if entry["op"] not in {"metric_diagnostics", "boundary"}
        }
        blocks = [_basis_block(bundle, manifest, plan, reachable, step_audit)]
    if spec.kind == "scalar":
        blocks.extend(_scalar_blocks(bundle, manifest, spec, replay))
    elif spec.kind == "table":
        table, = manifest.tables
        data = json.loads(_verified_file(directory / "table.json", table.sha256))
        preview = f"，工件中保留 {len(data['rows'])} 行" if data["truncated"] else ""
        keys = "、".join(data["key_columns"])
        text = f"表格共 {data['total_rows']} 行{preview}，行键为 {keys}。"
        evidence = [EvidenceRef(
            run_id=bundle.run_id, artifact_id=table.id, artifact_sha256=table.sha256, entry_id=table.id,
        )]
        diagnostics = next((entry for entry in audit_entries if entry["op"] == "metric_diagnostics"), None)
        if diagnostics is not None:
            text += _table_diagnostics(diagnostics, 800 - len(text))
            evidence.append(EvidenceRef(
                run_id=bundle.run_id, artifact_id=bundle.published.replay_id,
                artifact_sha256=bundle.replay_sha256, entry_id="metric_diagnostics",
            ))
        blocks.append(AnswerBlock(claim_id="table_summary", text=text, evidence=evidence))
    else:
        plot, = manifest.tables
        chart, = manifest.charts
        data = json.loads(_verified_file(directory / "plot-data.json", plot.sha256))
        blocks.append(AnswerBlock(
            claim_id="chart_summary",
            text=f"柱状图横轴为 {data['x']}，纵轴为 {data['y']}，共 {len(data['points'])} 个数据点。",
            evidence=[
                EvidenceRef(run_id=bundle.run_id, artifact_id=record.id,
                            artifact_sha256=record.sha256, entry_id=record.id)
                for record in (plot, chart)
            ],
        ))
    published = bundle.published.model_copy(update={
        "metric_ids": [fact.metric_id for fact in manifest.metrics],
        "table_ids": [record.id for record in manifest.tables],
        "chart_ids": [record.id for record in manifest.charts],
        "warning_codes": manifest.warnings,
        "verification_level": manifest.verification_level,
        "basis_card": manifest.basis_card,
    })
    return CompletedAnswer(status="completed", blocks=blocks, published=published)
