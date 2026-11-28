"""Render verified DSL evidence with fixed answer templates."""

import json
from hashlib import sha256
from itertools import islice
from pathlib import Path

from agent_app.schemas import AnswerBlock, CompletedAnswer, EvidenceRef, Filter, PlanOut, ResultManifest
from agent_app.verify.verifier import VerificationError, VerifiedBundle

_OPERATORS = {
    "eq": "=", "ne": "≠", "lt": "<", "lte": "≤", "gt": ">", "gte": "≥",
    "is_null": "为空", "is_not_null": "非空", "in": "属于",
}


def _render_filter(predicate: Filter) -> str:
    expression = f"{predicate.column_id} {_OPERATORS[predicate.operator]}"
    if predicate.value is not None:
        expression += " " + json.dumps(predicate.value, ensure_ascii=False)
    return expression


def _verified_file(path: Path, expected_sha256: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise VerificationError("INVARIANT_VIOLATION", "A published artifact failed its hash check")
    return data


def _basis_block(bundle: VerifiedBundle, manifest: ResultManifest, plan: PlanOut) -> AnswerBlock:
    basis = manifest.basis_card
    steps = {step.id: step for step in plan.steps}
    source, groups = plan.result.source, []
    while source in steps:
        step = steps[source]
        if step.op == "aggregate":
            groups.append("、".join(step.options.group_by) or "全表汇总")
        source = step.inputs[0]

    predicates = [_render_filter(predicate) for predicate in basis.filters]
    for item in basis.per_item_filters or []:
        predicates.extend(f"{item.output} 应用 {_render_filter(predicate)}" for predicate in item.filters)
    conditions = "，".join(predicates) or "无"
    if len(conditions) > 400:
        conditions = conditions[:399] + "…（完整条件见口径卡）"
    grouping = " → ".join(reversed(groups)) or "无"
    if len(grouping) > 230:
        grouping = grouping[:229] + "…（完整分组见复现清单）"
    denominator = "。均值以有效非空行计数为分母" if basis.denominator == "valid_non_null_rows" else ""
    return AnswerBlock(
        claim_id="basis",
        text=f"验证级别 {manifest.verification_level}。筛选条件为 {conditions}。分组为 {grouping}{denominator}。",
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
    blocks = [_basis_block(bundle, manifest, plan)]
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
