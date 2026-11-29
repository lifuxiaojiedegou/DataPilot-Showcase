"""Render verified DSL evidence with fixed answer templates."""

import json
from collections import defaultdict
from hashlib import sha256
from itertools import islice
from pathlib import Path

from agent_app.runtime_core.dsl_engine import reachable_source_ids
from agent_app.schemas import AnswerBlock, CompletedAnswer, EvidenceRef, Filter, PlanOut, ResultManifest, Step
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

    multiple_datasets = len(reachable) - len(steps) > 1
    conditions = _basis_conditions(steps, multiple_datasets=multiple_datasets)
    grouping = " → ".join(groups) or "无"
    condition_hint = "…（完整条件见口径卡）"
    group_hint = "…（完整分组见复现清单）"
    condition_limit = 399 + len(condition_hint) if len(conditions) > 400 else len(conditions)
    group_limit = 229 + len(group_hint) if len(grouping) > 230 else len(grouping)
    denominator = "。均值以有效非空行计数为分母" if basis.denominator == "valid_non_null_rows" else ""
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
    if basis.warning_codes:
        details.append("。警告：" + "、".join(basis.warning_codes))
    suffix = denominator + "".join(details) + "。"
    prefix = f"验证级别 {manifest.verification_level}。筛选条件为 "
    group_label = "。分组为 "
    if details:
        available = 799 - len(prefix + group_label + suffix)
        group_limit = min(group_limit, max(available - condition_limit, available // 2))
        condition_limit = min(condition_limit, available - group_limit)
    if len(conditions) > 400 or len(conditions) > condition_limit:
        conditions = conditions[:condition_limit - len(condition_hint)] + condition_hint
    if len(grouping) > 230 or len(grouping) > group_limit:
        grouping = grouping[:group_limit - len(group_hint)] + group_hint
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


def _scalar_blocks(bundle: VerifiedBundle, manifest: ResultManifest, plan: PlanOut) -> list[AnswerBlock]:
    units = {field.field: field.unit for field in plan.result.fields}
    metrics = iter(manifest.metrics)
    chunk_size = (len(manifest.metrics) + 6) // 7
    blocks = []
    while group := list(islice(metrics, chunk_size)):
        values, evidence = [], []
        for fact in group:
            if fact.status == "unavailable":
                values.append(f"{fact.metric_id} 不可用（原因：{fact.reason_code}）")
            else:
                unit = units[fact.metric_id]
                suffix = f" {unit}" if unit is not None else ""
                values.append(f"{fact.metric_id} 为 {fact.canonical_value}{suffix}")
            evidence.append(EvidenceRef(
                run_id=bundle.run_id, artifact_id=bundle.published.result_id,
                artifact_sha256=bundle.published.result_sha256, entry_id=fact.metric_id,
            ))
        blocks.append(AnswerBlock(
            claim_id=f"summary_{len(blocks) + 1}", text="，".join(values) + "。", evidence=evidence,
        ))
    return blocks


def synthesize_answer(bundle: VerifiedBundle) -> CompletedAnswer:
    directory = bundle.published_dir
    manifest = ResultManifest.model_validate_json(_verified_file(directory / "manifest.json", bundle.published.result_sha256))
    replay = json.loads(_verified_file(directory / "replay.json", bundle.replay_sha256))
    plan = PlanOut.model_validate(replay["plan"])
    reachable = reachable_source_ids(replay["plan"])
    step_audit = {entry["step_id"]: entry for entry in replay.get("step_audit", [])}
    blocks = [_basis_block(bundle, manifest, plan, reachable, step_audit)]
    if plan.result.kind == "scalar":
        blocks.extend(_scalar_blocks(bundle, manifest, plan))
    elif plan.result.kind == "table":
        table, = manifest.tables
        data = json.loads(_verified_file(directory / "table.json", table.sha256))
        preview = f"，工件中保留 {len(data['rows'])} 行" if data["truncated"] else ""
        keys = "、".join(data["key_columns"])
        blocks.append(AnswerBlock(
            claim_id="table_summary",
            text=f"表格共 {data['total_rows']} 行{preview}，行键为 {keys}。",
            evidence=[EvidenceRef(
                run_id=bundle.run_id, artifact_id=table.id, artifact_sha256=table.sha256, entry_id=table.id,
            )],
        ))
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
