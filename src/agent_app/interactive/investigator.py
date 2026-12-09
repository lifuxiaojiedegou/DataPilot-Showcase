"""Controlled multi-step agentic investigation loop over verified DSL steps."""

from __future__ import annotations

import json
import logging
import re

_LOG = logging.getLogger(__name__)
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any

from agent_app.budget import (
    BudgetConfig,
    BudgetExhaustedError,
    BudgetGuard,
    ModelCallMetadata,
    bind_call_deadline,
    consume_model_usage,
    estimate_tokens_upper_bound,
    get_model_metadata,
)
from agent_app.dsl.validator import (
    REGISTERED_PYTHON_INVARIANTS,
    PlanValidationError,
    ValidatedPythonIntent,
    _FORECAST_INTENT,
    validate_plan,
    validate_python_intent,
)
from agent_app.llm.client import (
    LlmClientError,
    LlmCompatRetryError,
    LlmOutputTruncatedError,
    LlmResponseFormatError,
    OpenAICompatibleClient,
)
from agent_app.llm.config import LlmSettings, build_budget_config
from agent_app.llm.planner import _SYSTEM_PROMPT_DSL, _SYSTEM_PROMPT_PYTHON_SUFFIX, parse_plan_proposal
from agent_app.llm.tools import (
    build_investigator_tools,
    format_assistant_tool_call_message,
    format_tool_result_message,
    tool_call_to_investigator_action,
)
from agent_app.planner.base import CodegenProvider
from agent_app.planner.service import safe_plan_feedback
from agent_app.sandbox.dsl_runner import DslRunnerError, run_dsl_plan
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.profile_runner import ProfileExecutionError, project_columns_for_plan, run_profile_dataset
from agent_app.sandbox.python_check import PythonShapeError, check_python_candidate
from agent_app.sandbox.python_runner import PythonRunnerError, make_failure, run_python_candidate
from agent_app.schemas import (
    Candidate,
    CodegenIn,
    Context,
    Failure,
    HealIn,
    PlanOut,
    ProfileOut,
    PythonIntent,
)
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord
from agent_app.synthesize.templates import _render_filter
from agent_app.verify.verifier import VerificationError, verify_and_publish_python

from .guidance import is_guidance_question
from .refinement import filter_followup_values
from .schemas import InvestigationFinding, InvestigationReport, InvestigationStepResult, TurnMemory

_INVESTIGATION_INTENT = re.compile(
    r"为什么|为何|原因|归因|驱动因素|主要驱动|怎么回事|拉动|贡献拆解|"
    r"深入分析|深度分析|全面分析|全面诊断|诊断一下|拆解.{0,8}原因|对比.{0,12}拆解|波动.{0,8}原因|"
    r"\b(?:why|root cause|diagnos[ei]|deep dive|investigat[ei]|attribution|driver analysis)\b",
    re.IGNORECASE | re.ASCII,
)

_MAX_STEPS = 6
_MAX_STEP_RETRIES = 2
_MAX_PREVIEW_ROWS = 20

_INVESTIGATOR_SYSTEM_PROMPT = (
    "You are an autonomous business & financial data investigator running a controlled multi-step DSL loop.\n"
    "You NEVER see raw dataset rows — only schema metadata (column IDs, labels, kinds, date_range) and verified aggregated results of steps you already executed.\n"
    "At each turn, return ONE JSON object with EITHER:\n"
    '1) {"action":"query","title":"简短中文步骤名(<=30字)","rationale":"这一步验证什么假设(<=80字)","plan":<valid DSL PlanOut>}\n'
    '2) {"action":"conclude","headline":"一句直击核心原因的中文结论(<=35字)","summary":"2-3句流畅自然的中文商业归因总结，直接回答用户问题","findings":[{"claim":"清晰易懂的中文业务发现(<=100字)","evidence_steps":[1,2]}],"recommendations":["可执行业务改进建议1(<=80字)","可执行业务改进建议2(<=80字)"],"caveats":["口径说明或局限(可选，<=60字)"],"next_questions":["下一步建议追问1","下一步建议追问2"]}\n'
    "Investigation rules:\n"
    "- Run 2 to 6 complementary verified DSL queries before concluding (typically 3-4 steps for simple comparisons, up to 6 for rich multi-dimensional diagnostics; stop as soon as the root cause is clear).\n"
    "- For monthly/weekly/quarterly/yearly trends or period comparisons on a date/timestamp column, use the native `date_trunc` op (`unit: week|month|quarter|year`, `output: <bucket_col>`) followed by `aggregate(group_by=[<bucket_col>])` and `sort` in ONE verified DSL step; then drill down into specific periods/categories/regions in follow-up steps. NEVER put conflicting date filters in the same step.\n"
    "- Every plan MUST be valid route='dsl' using listed dataset & column IDs. Never invent columns or SQL. For scalar filtered aggregations, omit boundary or let the host guard empty rows. For tables, always include non-empty key_columns matching output field names.\n"
    "- WRITING STYLE for conclude: write like a senior business analyst briefing a manager in crisp, natural Chinese. NEVER dump raw English field aliases (amount_sum, order_cnt, order_date), filter operators (>=, <=), or key=value logs into headline, summary, or findings. Make summary a concise big-picture answer, and findings 2-4 distinct supporting bullets (do not repeat the exact same sentences).\n"
    "- STRICT SCHEMA GROUNDING for next_questions: every suggestion in next_questions MUST be directly answerable using ONLY the columns that actually exist in available_columns. NEVER ask about columns absent from the table (such as 主播/场次/SKU/库存/缺货/物流/广告/竞品/退货原因/用户画像). Phrase each next_question as a concrete query over real table dimensions/metrics (e.g. '按 customer_tier 拆解抖音直播的退款订单分布').\n"
    "- STRICT NUMERICAL GROUNDING for conclude: every number in headline, summary, findings, recommendations, and caveats MUST come verbatim from the verified step outputs OR the host-computed verified_comparisons (differences, growth %, multiples, category shares). Never invent or mentally compute unverified figures.\n"
    "- ACTIONABLE RECOMMENDATIONS: whenever the user asks for suggestions/actions or a clear anomaly/driver is identified, include 2-3 concrete, practical Chinese business recommendations in `recommendations` grounded in the verified findings (keep recommendations qualitative or cite only verbatim verified figures so they are never rejected by numerical grounding).\n"
    "- SEMANTIC METRIC DEFINITIONS: when `business_definitions` are provided in the input, strictly follow those metric formulas, filter rules, units, and recommended routes.\n\n"
    "DSL protocol:\n" + _SYSTEM_PROMPT_DSL
)

_SYNTHESIS_ONLY_NOTE = (
    "You have reached the maximum number of verified query steps. "
    'You MUST now conclude (call conclude_investigation or return {"action":"conclude",...}) in crisp, natural Chinese business prose synthesizing ONLY the verified step outputs and host-computed verified_comparisons above. '
    "Always include 2-3 actionable Chinese recommendations in 'recommendations' grounded in the verified findings (keep recommendations qualitative or cite only verbatim verified figures). "
    "Never dump raw column aliases or filter expressions, and never invent any unverified number."
)

_INVESTIGATOR_PYTHON_GUIDE = (
    "\n\nSandbox Python step rules (run_python_step):\n"
    "- Prefer run_dsl_step whenever standard sum/avg/count/min/max/filter/group_by suffices.\n"
    "- Call run_python_step ONLY when a step genuinely needs outside-DSL math such as gross margin %, refund rate %, "
    "category share %, derived ratios, or multi-metric formulas. Result kind must be 'scalar' or 'table' (not chart), "
    "source=<dataset_id>, and invariants chosen from python_invariants (NEVER use bounded_0_1 on 0..100% fields).\n"
    + _SYSTEM_PROMPT_PYTHON_SUFFIX
)


def is_investigation_question(question: str) -> bool:
    text = question.strip()
    if not text or is_guidance_question(text):
        return False
    if _FORECAST_INTENT.search(text):
        return False
    if filter_followup_values(text) is not None:
        return False
    return bool(_INVESTIGATION_INTENT.search(text))


@dataclass(frozen=True)
class InvestigationOutcome:
    run_id: str
    report: InvestigationReport | None = None
    failure: Failure | None = None
    failure_stage: str | None = None
    container_triggered: bool = False
    model_call_count: int = 0
    dsl_run_count: int = 0
    python_run_count: int = 0
    plan_retry_count: int = 0
    published_path: Path | None = None


def _col_labels_for_profiles(profiles: Mapping[str, ProfileOut]) -> dict[str, str]:
    single = len(profiles) == 1
    labels: dict[str, str] = {}
    for dataset_id, profile in profiles.items():
        for col in profile.columns:
            label = col.label.strip()
            if not label:
                continue
            labels[f"{dataset_id}.{col.id}"] = label
            if single:
                labels[col.id] = label
    return labels


def _reachable_plan_steps(plan: PlanOut) -> list[Any]:
    by_id = {step.id: step for step in plan.steps}
    visited: set[str] = set()
    ordered: list[Any] = []

    def _visit(step_id: str) -> None:
        if step_id in visited or step_id not in by_id:
            return
        visited.add(step_id)
        step = by_id[step_id]
        for inp in step.inputs:
            _visit(inp)
        ordered.append(step)

    _visit(plan.result.source)
    return ordered


def _collect_reachable_filters(plan: PlanOut) -> list[Any]:
    predicates: list[Any] = []
    for step in _reachable_plan_steps(plan):
        if step.op == "filter":
            predicates.extend(step.options.filters)
        elif step.op == "aggregate":
            for agg in step.options.aggregations:
                if agg.filters:
                    predicates.extend(agg.filters)
    return predicates


def _validate_step_filter_consistency(
    title: str,
    plan: PlanOut,
    profiles: Mapping[str, ProfileOut],
) -> str | None:
    """Reject silent filter omissions or dead filter steps before executing Docker."""
    reachable = _reachable_plan_steps(plan)
    reachable_ids = {step.id for step in reachable}
    dead_filters = [step.id for step in plan.steps if step.op == "filter" and step.id not in reachable_ids]
    if dead_filters:
        return (
            f"Filter step(s) {dead_filters} are NOT connected to result.source '{plan.result.source}'. "
            "Pass the filter step id in the next step's inputs so the filter actually executes."
        )

    filters = _collect_reachable_filters(plan)
    date_col_ids = {
        col.id
        for profile in profiles.values()
        for col in profile.columns
        if col.kind in {"date", "timestamp"}
    }
    date_filters = [f for f in filters if f.column_id in date_col_ids]

    # If the step title specifies a single month (e.g. "2月销售额" or "3月按品类拆分"), require a matching date filter!
    months_in_title = sorted({int(m.group(1)) for m in _MONTH_RE.finditer(title) if 1 <= int(m.group(1)) <= 12})
    if len(months_in_title) == 1 and date_col_ids:
        target_month = months_in_title[0]
        if not date_filters:
            mm = f"{target_month:02d}"
            return (
                f"Step title '{title}' specifies month {target_month} ({target_month}月), "
                "but your DSL plan has NO reachable date filter (it would aggregate the whole table!). "
                f"Add an op='filter' step on the date column (e.g. gte 'YYYY-{mm}-01' and lte 'YYYY-{mm}-28/31') "
                "and connect it as input to the aggregate step."
            )
        filter_months = {
            int(m.group(2))
            for f in date_filters
            if isinstance(f.value, str)
            for m in _ISO_DATE_RE.finditer(f.value)
        }
        if filter_months and target_month not in filter_months:
            return (
                f"Step title '{title}' says {target_month}月, but the date filter uses month(s) {sorted(filter_months)}. "
                f"Align the date filter with {target_month}月."
            )

    if re.search(r"排除退款|未退款|不含退款|剔除退款", title) and not any(
        f.column_id not in date_col_ids for f in filters
    ):
        return (
            f"Step title '{title}' says to exclude refunds, but your DSL plan has no refund filter. "
            "Add a filter on the refund column (e.g. eq false)."
        )
    return None


def _humanize_basis(plan: PlanOut, col_labels: Mapping[str, str]) -> str:
    filters: list[str] = []
    groups: list[str] = []
    for step in _reachable_plan_steps(plan):
        if step.op == "filter":
            for predicate in step.options.filters:
                rendered = _render_filter(predicate)
                label = col_labels.get(predicate.column_id, predicate.column_id)
                if label != predicate.column_id and rendered.startswith(predicate.column_id):
                    rendered = label + rendered[len(predicate.column_id):]
                rendered = rendered.replace("= false", "= 否").replace("= true", "= 是")
                filters.append(rendered)
        elif step.op == "aggregate":
            for agg in step.options.aggregations:
                for predicate in agg.filters or ():
                    rendered = _render_filter(predicate)
                    label = col_labels.get(predicate.column_id, predicate.column_id)
                    if label != predicate.column_id and rendered.startswith(predicate.column_id):
                        rendered = label + rendered[len(predicate.column_id):]
                    rendered = rendered.replace("= false", "= 否").replace("= true", "= 是")
                    filters.append(rendered)
            for gid in step.options.group_by:
                groups.append(col_labels.get(gid, gid))
    filter_text = "，".join(dict.fromkeys(filters)) if filters else "无筛选"
    group_text = "、".join(dict.fromkeys(groups)) if groups else "全表汇总"
    return f"筛选：{filter_text}；分组：{group_text}"


def _humanize_python_basis(intent: PythonIntent, col_labels: Mapping[str, str]) -> str:
    parts: list[str] = ["沙箱 Python 审计"]
    filters = [_render_filter(f, col_labels) for f in intent.basis_card.filters]
    if filters:
        parts.append(f"筛选：{'，'.join(filters)}")
    if intent.basis_card.denominator:
        parts.append(f"分母：{intent.basis_card.denominator}")
    if intent.invariants:
        parts.append(f"核验不变量：{'、'.join(intent.invariants)}")
    return " · ".join(parts)


def _extract_step_outputs(
    plan: PlanOut | PythonIntent,
    outputs: Mapping[str, Any],
    col_labels: Mapping[str, str],
) -> tuple[str, list[dict[str, object]], list[str], list[dict[str, object]], dict[str, str], int]:
    result_raw = outputs.get("result.json")
    result_doc = json.loads(result_raw.data.decode("utf-8")) if result_raw is not None else {}
    if isinstance(result_doc, dict) and isinstance(result_doc.get("output"), dict):
        out_summary = result_doc["output"]
    elif isinstance(result_doc, dict) and isinstance(result_doc.get("summary"), dict):
        out_summary = result_doc["summary"]
    else:
        out_summary = result_doc if isinstance(result_doc, dict) else {}

    if out_summary.get("status") == "empty" or result_doc.get("status") == "empty":
        return "empty", [], [], [], {}, 0

    kind = out_summary.get("kind") or plan.result.kind
    metrics: list[dict[str, object]] = []
    table_columns: list[str] = []
    table_rows: list[dict[str, object]] = []
    table_units: dict[str, str] = {}
    row_count = 0

    if kind == "scalar":
        raw_fields = out_summary.get("fields") or {}
        if isinstance(raw_fields, dict):
            for name, info in raw_fields.items():
                if not isinstance(info, dict):
                    continue
                display = col_labels.get(name, name)
                metrics.append({
                    "name": display,
                    "value": info.get("value"),
                    "unit": info.get("unit"),
                    "row_count": info.get("row_count"),
                })
                if isinstance(info.get("row_count"), int):
                    row_count = max(row_count, info["row_count"])
        return "scalar", metrics, table_columns, table_rows, table_units, row_count or (1 if metrics else 0)

    table_raw = outputs.get("table.json")
    plot_raw = outputs.get("plot-data.json")
    if table_raw is not None:
        table_doc = json.loads(table_raw.data.decode("utf-8"))
        raw_cols = table_doc.get("columns") or []
        raw_units = table_doc.get("units") or {}
        raw_rows = table_doc.get("rows") or []
        row_count = int(table_doc.get("total_rows", len(raw_rows)))
        col_list = list(raw_cols.keys()) if isinstance(raw_cols, dict) else list(raw_cols)
        mapped_names = [col_labels.get(col, col) for col in col_list]
        table_columns = mapped_names
        for orig, mapped in zip(col_list, mapped_names, strict=True):
            if orig in raw_units and raw_units[orig]:
                table_units[mapped] = str(raw_units[orig])
        for row in raw_rows[:_MAX_PREVIEW_ROWS]:
            if isinstance(row, dict):
                table_rows.append({
                    mapped: row.get(orig)
                    for orig, mapped in zip(col_list, mapped_names, strict=True)
                })
        return "table", metrics, table_columns, table_rows, table_units, row_count

    if plot_raw is not None:
        plot_doc = json.loads(plot_raw.data.decode("utf-8"))
        x_raw = str(plot_doc.get("x") or "x")
        y_raw = str(plot_doc.get("y") or "y")
        x_name = col_labels.get(x_raw, x_raw)
        y_name = col_labels.get(y_raw, y_raw)
        table_columns = [x_name, y_name]
        if plot_doc.get("unit"):
            table_units[y_name] = str(plot_doc["unit"])
        points = plot_doc.get("points") or []
        row_count = len(points)
        for pt in points[:_MAX_PREVIEW_ROWS]:
            if isinstance(pt, dict):
                table_rows.append({x_name: pt.get(x_raw, pt.get("x")), y_name: pt.get(y_raw, pt.get("y"))})
        return "chart", metrics, table_columns, table_rows, table_units, row_count

    return kind if kind in {"scalar", "table", "chart"} else "table", metrics, table_columns, table_rows, table_units, row_count


_MALFORMED_EXP_RE = re.compile(r"\d+(?:\.\d+)?[eE][+-]?\d+")
_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_ISO_YQ_RE = re.compile(r"\b(\d{4})[-/]?[Qq]([1-4])\b")
_ISO_YM_RE = re.compile(r"\b(\d{4})[-/](0?[1-9]|1[0-2])\b")
_MONTH_RANGE_RE = re.compile(r"(?<!\d)(0?[1-9]|1[0-2])\s*(?:-|–|—|~|～|到|至)\s*(0?[1-9]|1[0-2])\s*月")
_YEAR_RE = re.compile(r"(?<!\d)(\d{4})\s*年")
_MONTH_RE = re.compile(r"(?<!\d)(\d{1,2})\s*月")
_DAY_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[日号]")
_QUARTER_RE = re.compile(r"(?:[Qq]\s*([1-4])|第\s*([1-4])\s*季度)")
_STEP_REF_RE = re.compile(r"(?:步骤\s*(\d+)|第\s*(\d+)\s*步|\b[Ss]tep\s*(\d+)\b)")
_TOP_REF_RE = re.compile(r"(?:前\s*(\d+)\s*[大名个位项类行]|\b[Tt]op\s*(\d+)\b)")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(万|千|%|％|倍)?"
)
_IDENT_DIGIT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*\b")


def _to_decimal(val: Any) -> Decimal | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, (int, float)):
        try:
            d = Decimal(str(val))
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    if isinstance(val, str):
        cleaned = val.strip().replace(",", "")
        if not cleaned:
            return None
        try:
            d = Decimal(cleaned)
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    return None


def _human_metric_label(name: str, unit: str | None = None) -> str:
    low = name.strip().lower()
    if any(k in low for k in ("amount", "sales", "revenue", "gmv", "price", "total_cny")):
        return "销售额"
    if any(k in low for k in ("order_cnt", "order_count", "orders", "cnt", "count")):
        return "订单数"
    if "avg" in low or "mean" in low:
        return "均值"
    if "profit" in low or "income" in low:
        return "利润"
    if "refund" in low:
        return "退款"
    if unit and unit.upper() in {"CNY", "RMB"}:
        return "金额"
    return name


def _format_num(val: Decimal, unit: str | None = None) -> str:
    if val == val.to_integral_value():
        num_str = f"{int(val):,}"
    else:
        num_str = f"{val.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,}"
        if "." in num_str:
            num_str = num_str.rstrip("0").rstrip(".")
    if not unit:
        return num_str
    u = unit.strip()
    if u.upper() in {"CNY", "RMB"}:
        return f"{num_str} 元"
    return f"{num_str} {u}"


def _step_scalar_metrics(step: InvestigationStepResult) -> list[tuple[str, Decimal, str | None]]:
    items: list[tuple[str, Decimal, str | None]] = []
    if step.metrics:
        for m in step.metrics:
            d = _to_decimal(m.get("value"))
            if d is not None:
                items.append((str(m.get("name") or "metric"), d, str(m["unit"]) if m.get("unit") else None))
        return items
    if len(step.table_rows) == 1:
        for k, v in step.table_rows[0].items():
            d = _to_decimal(v)
            if d is not None:
                items.append((k, d, step.table_units.get(k)))
    return items


@dataclass(frozen=True)
class _VerifiedComparisons:
    notes: tuple[str, ...]
    derived_numbers: tuple[Decimal, ...]


def _compute_verified_comparisons(steps: Sequence[InvestigationStepResult]) -> _VerifiedComparisons:
    """Deterministically compute exact cross-step diffs/multiples/growth and table shares."""
    succeeded = [s for s in steps if s.status != "failed"]
    notes: list[str] = []
    derived: list[Decimal] = []

    scalar_steps = [(s, _step_scalar_metrics(s)) for s in succeeded]
    scalar_steps = [(s, ms) for s, ms in scalar_steps if ms]
    for i in range(len(scalar_steps)):
        step_a, metrics_a = scalar_steps[i]
        for j in range(i + 1, len(scalar_steps)):
            step_b, metrics_b = scalar_steps[j]
            b_by_name = {name: (val, unit) for name, val, unit in metrics_b}
            pair_parts: list[str] = []
            for name_a, val_a, unit_a in metrics_a:
                matched = b_by_name.get(name_a)
                if matched is None and len(metrics_a) == 1 and len(metrics_b) == 1:
                    matched = (metrics_b[0][1], metrics_b[0][2])
                if matched is None:
                    continue
                val_b, unit_b = matched
                unit = unit_b or unit_a
                diff = val_b - val_a
                derived.extend([diff, abs(diff)])
                label = _human_metric_label(name_a, unit)
                desc = f"{label}从 {_format_num(val_a, unit)} 变为 {_format_num(val_b, unit)}（变化 {'+' if diff > 0 else ''}{_format_num(diff, unit)}"
                if val_a != 0:
                    multiple = val_b / val_a
                    growth_mult = diff / val_a
                    pct = growth_mult * Decimal(100)
                    derived.extend([multiple, abs(multiple), growth_mult, abs(growth_mult), pct, abs(pct)])
                    pct_1 = pct.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                    mult_1 = multiple.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                    desc += f"，{'增长' if pct >= 0 else '下降'} {abs(pct_1)}%，约为 {mult_1} 倍"
                desc += "）"
                pair_parts.append(desc)
            if pair_parts:
                notes.append(f"步骤 {step_b.step_index}「{step_b.title}」对比步骤 {step_a.step_index}「{step_a.title}」：" + "；".join(pair_parts))

    # Within-step grouped table shares & totals
    for step in succeeded:
        if len(step.table_rows) < 2:
            continue
        dim_cols = [c for c in step.table_columns if not any(_to_decimal(r.get(c)) is not None for r in step.table_rows)]
        num_cols = [c for c in step.table_columns if c not in dim_cols]
        if not dim_cols or not num_cols:
            continue
        dim_col = dim_cols[0]
        for ncol in num_cols[:2]:
            vals: list[tuple[str, Decimal]] = []
            for row in step.table_rows:
                d = _to_decimal(row.get(ncol))
                if d is not None and d >= 0:
                    vals.append((str(row.get(dim_col) or ""), d))
            total = sum((v for _, v in vals), Decimal(0))
            if len(vals) < 2 or total <= 0:
                continue
            derived.append(total)
            vals.sort(key=lambda item: item[1], reverse=True)
            share_parts: list[str] = []
            for key_label, v in vals[:4]:
                pct = (v / total) * Decimal(100)
                derived.append(pct)
                pct_1 = pct.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                share_parts.append(f"{key_label} {_format_num(v, step.table_units.get(ncol))}（占 {pct_1}%）")
            if len(vals) >= 2:
                top2_sum = vals[0][1] + vals[1][1]
                top2_pct = (top2_sum / total) * Decimal(100)
                derived.extend([top2_sum, top2_pct])
            notes.append(
                f"步骤 {step.step_index}「{step.title}」中{_human_metric_label(ncol, step.table_units.get(ncol))}合计 {_format_num(total, step.table_units.get(ncol))}："
                + "，".join(share_parts)
            )
    return _VerifiedComparisons(notes=tuple(notes), derived_numbers=tuple(derived))


def _collect_grounded_numbers(
    steps: Sequence[InvestigationStepResult],
    comparisons: _VerifiedComparisons,
) -> tuple[set[Decimal], set[Decimal]]:
    """Return (exact_integers, fractional_targets) from verified steps + host comparisons."""
    exact_ints: set[Decimal] = set()
    fracs: set[Decimal] = set()

    def _add(val: Decimal | None) -> None:
        if val is None or not val.is_finite():
            return
        if val == val.to_integral_value():
            exact_ints.add(val.to_integral_value())
            exact_ints.add(abs(val.to_integral_value()))
        else:
            fracs.add(val)
            fracs.add(abs(val))

    succeeded = [s for s in steps if s.status != "failed"]
    _add(Decimal(len(succeeded)))
    for step in succeeded:
        _add(Decimal(step.step_index))
        _add(Decimal(step.row_count))
        if step.status == "empty":
            _add(Decimal(0))
        for m in step.metrics:
            _add(_to_decimal(m.get("value")))
            _add(_to_decimal(m.get("row_count")))
        for row in step.table_rows:
            for v in row.values():
                _add(_to_decimal(v))
    for d in comparisons.derived_numbers:
        _add(d)
    return exact_ints, fracs


def _mask_grounded_context_labels(
    text: str, *, question: str, steps: Sequence[InvestigationStepResult],
) -> str:
    """Mask ONLY calendar/ordinal/identifier tokens that actually exist in question or verified steps."""
    table_str_values = [
        str(v)
        for s in steps
        for row in s.table_rows
        for v in row.values()
        if isinstance(v, str) and v.strip()
    ]
    source_blob = "\n".join(
        [question]
        + [s.title for s in steps]
        + [s.basis_text for s in steps]
        + [str(c) for s in steps for c in s.table_columns]
        + table_str_values
    )
    allowed_years: set[int] = set()
    allowed_months: set[int] = set()
    allowed_days: set[int] = set()
    allowed_quarters: set[int] = set()
    for m in _ISO_DATE_RE.finditer(source_blob):
        allowed_years.add(int(m.group(1)))
        allowed_months.add(int(m.group(2)))
        allowed_days.add(int(m.group(3)))
    for m in _ISO_YQ_RE.finditer(source_blob):
        allowed_years.add(int(m.group(1)))
        allowed_quarters.add(int(m.group(2)))
    for m in _ISO_YM_RE.finditer(source_blob):
        allowed_years.add(int(m.group(1)))
        allowed_months.add(int(m.group(2)))
    for m in _MONTH_RANGE_RE.finditer(source_blob):
        allowed_months.add(int(m.group(1)))
        allowed_months.add(int(m.group(2)))
    for m in _YEAR_RE.finditer(source_blob):
        allowed_years.add(int(m.group(1)))
    for m in _MONTH_RE.finditer(source_blob):
        allowed_months.add(int(m.group(1)))
    for m in _DAY_RE.finditer(source_blob):
        allowed_days.add(int(m.group(1)))
    for m in _QUARTER_RE.finditer(source_blob):
        allowed_quarters.add(int(m.group(1) or m.group(2)))

    allowed_idents = {m.group(0).lower() for m in _IDENT_DIGIT_RE.finditer(source_blob)}
    max_step = max((s.step_index for s in steps), default=0)
    max_rows = max((s.row_count for s in steps), default=0)

    working = _IDENT_DIGIT_RE.sub(
        lambda m: " " if m.group(0).lower() in allowed_idents else m.group(0),
        text,
    )
    working = _ISO_DATE_RE.sub(
        lambda m: " "
        if (int(m.group(1)) in allowed_years and int(m.group(2)) in allowed_months and int(m.group(3)) in allowed_days)
        else m.group(0),
        working,
    )
    working = _ISO_YQ_RE.sub(
        lambda m: " "
        if (int(m.group(1)) in allowed_years and int(m.group(2)) in allowed_quarters)
        else m.group(0),
        working,
    )
    working = _ISO_YM_RE.sub(
        lambda m: " "
        if (int(m.group(1)) in allowed_years and int(m.group(2)) in allowed_months)
        else m.group(0),
        working,
    )
    working = _MONTH_RANGE_RE.sub(
        lambda m: " "
        if (int(m.group(1)) in allowed_months and int(m.group(2)) in allowed_months)
        else m.group(0),
        working,
    )
    working = _YEAR_RE.sub(lambda m: " " if int(m.group(1)) in allowed_years else m.group(0), working)
    working = _MONTH_RE.sub(lambda m: " " if int(m.group(1)) in allowed_months else m.group(0), working)
    working = _DAY_RE.sub(lambda m: " " if int(m.group(1)) in allowed_days else m.group(0), working)
    working = _QUARTER_RE.sub(
        lambda m: " " if int(m.group(1) or m.group(2)) in allowed_quarters else m.group(0),
        working,
    )
    working = _STEP_REF_RE.sub(
        lambda m: " " if 1 <= int(m.group(1) or m.group(2) or m.group(3)) <= max_step else m.group(0),
        working,
    )
    working = _TOP_REF_RE.sub(
        lambda m: " " if 1 <= int(m.group(1) or m.group(2)) <= max(max_rows, max_step, 5) else m.group(0),
        working,
    )
    return working


def _number_is_grounded(raw_num: str, suffix: str | None, exact_ints: set[Decimal], fracs: set[Decimal]) -> bool:
    parsed = _to_decimal(raw_num)
    if parsed is None:
        return False
    scale = Decimal(10000) if suffix == "万" else Decimal(1000) if suffix == "千" else Decimal(1)
    candidates = [parsed * scale, abs(parsed * scale)]
    has_decimal = "." in raw_num
    for cand in candidates:
        if cand == cand.to_integral_value() and cand.to_integral_value() in exact_ints:
            return True
        if scale != 1:
            tol = Decimal("55") if suffix == "万" else Decimal("5.5")
            for target in (*exact_ints, *fracs):
                if abs(cand - target) <= tol and target >= 1000:
                    return True
        for target in fracs:
            if has_decimal:
                if abs(cand - target) <= Decimal("0.06"):
                    return True
            else:
                if cand == target.quantize(Decimal("1"), rounding=ROUND_HALF_UP):
                    return True
    return False


def _verify_investigation_text(
    text: str,
    *,
    question: str,
    steps: Sequence[InvestigationStepResult],
    comparisons: _VerifiedComparisons,
) -> bool:
    """Return True iff every numeric figure in investigation prose is grounded in verified steps or host comparisons."""
    if not text or not text.strip():
        return False
    if _MALFORMED_EXP_RE.search(text):
        return False
    exact_ints, fracs = _collect_grounded_numbers(steps, comparisons)
    working = _mask_grounded_context_labels(text, question=question, steps=steps)
    for match in _NUMBER_TOKEN_RE.finditer(working):
        raw_num, suffix = match.group(1), match.group(2)
        if not _number_is_grounded(raw_num, suffix, exact_ints, fracs):
            return False
    return True


def _deterministic_grounded_summary(
    question: str,
    steps: Sequence[InvestigationStepResult],
    comparisons: _VerifiedComparisons,
) -> tuple[str, str, list[InvestigationFinding]]:
    succeeded = [step for step in steps if step.status in {"completed", "empty"}]
    findings: list[InvestigationFinding] = []
    for step in succeeded:
        if step.status == "empty":
            claim = f"{step.title}：该条件下无匹配记录。"
        elif step.metrics:
            parts = [
                f"{_human_metric_label(str(m.get('name') or ''), str(m.get('unit') or '') or None)} "
                f"{_format_num(_to_decimal(m.get('value')) or Decimal(0), str(m.get('unit') or '') or None)}"
                for m in step.metrics
                if _to_decimal(m.get("value")) is not None
            ]
            claim = f"{step.title}：" + ("，".join(parts) if parts else f"共 {step.row_count} 行") + "。"
        elif step.table_rows:
            dim_cols = [c for c in step.table_columns if not any(_to_decimal(r.get(c)) is not None for r in step.table_rows)]
            num_cols = [c for c in step.table_columns if c not in dim_cols]
            num_col = num_cols[0] if num_cols else None
            preview_items = []
            for row in step.table_rows[:4]:
                dim_label = " · ".join(
                    str(row.get(c)) for c in dim_cols[:2] if row.get(c) is not None and str(row.get(c)).strip()
                )
                if dim_label and num_col and _to_decimal(row.get(num_col)) is not None:
                    d_val = _to_decimal(row.get(num_col))
                    assert d_val is not None
                    preview_items.append(f"{dim_label} {_format_num(d_val, step.table_units.get(num_col))}")
                else:
                    vals = [f"{k} {v}" for k, v in row.items() if v is not None]
                    if vals:
                        preview_items.append(" / ".join(vals))
            claim = f"{step.title}：" + "、".join(preview_items) + (" 等。" if len(step.table_rows) > 4 else "。")
        else:
            claim = f"{step.title}已完成核验（共 {step.row_count} 行）。"
        findings.append(InvestigationFinding(claim=claim[:500], evidence_steps=[step.step_index]))

    if comparisons.notes:
        headline = f"多步核验完成：{succeeded[-1].title}" if succeeded else "多步数据归因已完成"
        summary = "；".join(comparisons.notes[:2])[:1580] + "。"
    else:
        headline = f"已完成 {len(succeeded)} 步已验核拆解分析"
        summary = f"围绕「{question[:60]}」共完成 {len(succeeded)} 步确定性数据核验，关键数据拆解见下方发现与证据步骤。"
    return headline, summary, findings


_OUT_OF_SCHEMA_CONCEPTS = (
    "主播", "场次", "直播间", "库存", "缺货", "断货", "物流", "配送", "快递", "发货",
    "客服", "客诉", "差评", "好评", "评论", "退货原因", "退款原因", "原因码",
    "广告", "投放", "曝光", "点击率", "转化率", "流量", "竞品", "供应链", "供应商",
    "sku", "货号", "品牌", "商品详情", "年龄", "性别", "复购周期", "获客成本", "roi",
)


def _filter_schema_grounded_questions(
    raw_questions: Sequence[Any],
    profiles: Mapping[str, ProfileOut] | None,
) -> list[str]:
    col_labels = [
        col.label.strip()
        for profile in (profiles or {}).values()
        for col in profile.columns
        if col.label.strip()
    ]
    label_blob = " ".join(col_labels).lower()
    kept: list[str] = []
    seen: set[str] = set()
    for item in raw_questions:
        if not isinstance(item, str):
            continue
        q = item.strip()[:160]
        if not q or q in seen:
            continue
        low = q.lower()
        # Reject follow-ups asking about concepts that do not exist in the dataset schema.
        if any(term in low and term not in label_blob for term in _OUT_OF_SCHEMA_CONCEPTS):
            continue
        seen.add(q)
        kept.append(q)
        if len(kept) >= 4:
            break

    if kept or not profiles:
        return kept

    # Fallback: synthesize up to 2 guaranteed-answerable follow-ups from real dataset columns.
    all_cols = [col for profile in profiles.values() for col in profile.columns]
    metric = next(
        (c.label.strip() for c in all_cols if c.kind in {"decimal", "integer"} and "id" not in c.label.lower()),
        None,
    )
    dims = [
        c.label.strip() for c in all_cols
        if c.kind == "text" and "id" not in c.label.lower() and c.label.strip()
    ]
    date_col = next((c.label.strip() for c in all_cols if c.kind in {"date", "timestamp"}), None)
    fallbacks: list[str] = []
    if metric and dims:
        for dim in dims[:2]:
            fallbacks.append(f"按「{dim}」汇总「{metric}」")
    if metric and date_col and len(fallbacks) < 2:
        fallbacks.append(f"按「{date_col}」画「{metric}」的趋势图")
    return fallbacks[:2]


def _ground_conclusion(
    question: str,
    draft: dict[str, Any] | None,
    steps: Sequence[InvestigationStepResult],
    *,
    model_alias: str | None,
    total_elapsed_ms: int,
    profiles: Mapping[str, ProfileOut] | None = None,
    rag_sources: Sequence[str] = (),
) -> InvestigationReport:
    comparisons = _compute_verified_comparisons(steps)
    det_headline, det_summary, det_findings = _deterministic_grounded_summary(question, steps, comparisons)
    valid_step_indices = {step.step_index for step in steps if step.status != "failed"}
    verification_level = (
        "sandbox_audited" if any(step.route == "python" for step in steps) else "verified_dsl"
    )
    deduped_rag_sources = list(dict.fromkeys(str(s).strip() for s in rag_sources if str(s).strip()))[:12]

    def _ok_text(text: str) -> bool:
        return _verify_investigation_text(text, question=question, steps=steps, comparisons=comparisons)

    if not isinstance(draft, dict):
        return InvestigationReport(
            goal=question[:256],
            headline=det_headline,
            summary=det_summary,
            grounded=True,
            verification_level=verification_level,
            findings=det_findings,
            caveats=[],
            steps=list(steps),
            next_questions=[],
            total_elapsed_ms=total_elapsed_ms,
            model=model_alias,
            rag_sources=deduped_rag_sources,
        )

    raw_headline = str(draft.get("headline") or "").strip()[:256]
    raw_summary = str(draft.get("summary") or "").strip()[:1600]
    headline = raw_headline if raw_headline and _ok_text(raw_headline) else det_headline
    if raw_summary and _ok_text(raw_summary):
        summary = raw_summary
    elif raw_summary:
        # Sentence-level grounding: retain all verified sentences rather than discarding the entire summary
        # when a single sentence contains an unverified mental-math figure.
        sentences = [s.strip() for s in re.split(r"(?<=[。！？!?])\s*", raw_summary) if s.strip()]
        grounded_sents = [s for s in sentences if _ok_text(s)]
        joined_sents = "".join(grounded_sents).strip()[:1600]
        summary = joined_sents if len(joined_sents) >= 18 else det_summary
    else:
        summary = det_summary

    grounded_findings: list[InvestigationFinding] = []
    raw_findings = draft.get("findings")
    if isinstance(raw_findings, list):
        for item in raw_findings[:8]:
            if not isinstance(item, dict):
                continue
            claim = str(item.get("claim") or "").strip()[:500]
            if not claim or not _ok_text(claim):
                continue
            ev_steps = [
                int(idx) for idx in (item.get("evidence_steps") or [])
                if isinstance(idx, int) and idx in valid_step_indices
            ]
            grounded_findings.append(InvestigationFinding(
                claim=claim,
                evidence_steps=ev_steps or sorted(valid_step_indices)[:1],
            ))
    if not grounded_findings:
        grounded_findings = det_findings

    recommendations = [
        str(r).strip()[:300] for r in (draft.get("recommendations") or [])
        if isinstance(r, str) and r.strip() and _ok_text(r.strip())
    ][:5]

    caveats = [
        str(c).strip()[:300] for c in (draft.get("caveats") or [])
        if isinstance(c, str) and c.strip() and _ok_text(c.strip())
    ][:6]
    next_questions = _filter_schema_grounded_questions(draft.get("next_questions") or [], profiles)

    return InvestigationReport(
        goal=question[:256],
        headline=headline,
        summary=summary,
        grounded=True,
        verification_level=verification_level,
        findings=grounded_findings,
        recommendations=recommendations,
        caveats=caveats,
        steps=list(steps),
        next_questions=next_questions,
        total_elapsed_ms=total_elapsed_ms,
        model=model_alias,
        rag_sources=deduped_rag_sources,
    )


def _format_step_observation(step: InvestigationStepResult) -> str:
    payload: dict[str, Any] = {
        "step_index": step.step_index,
        "title": step.title,
        "status": step.status,
        "basis": step.basis_text,
        "row_count": step.row_count,
    }
    if step.metrics:
        payload["metrics"] = step.metrics
    if step.table_rows:
        payload["table"] = {
            "columns": step.table_columns,
            "units": step.table_units,
            "rows": step.table_rows,
        }
    if step.error_code:
        payload["error_code"] = step.error_code
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _execute_python_investigation_step(
    *,
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    session_id: str,
    step_run_id: str,
    step_index: int,
    step_title: str,
    step_rationale: str,
    validated_intent: ValidatedPythonIntent,
    profiles: Mapping[str, ProfileOut],
    dataset_records: Sequence[DatasetRecord],
    inputs_root: Path | None,
    step_published_root: Path,
    codegen_provider: CodegenProvider,
    authorized_python_approvals: frozenset[str],
    col_labels: Mapping[str, str],
    guard: BudgetGuard | None,
    deadline_monotonic: float | None,
    remaining_ms: Callable[[], int],
    business_definitions: Sequence[Mapping[str, str]] = (),
    max_heals: int = 1,
) -> tuple[InvestigationStepResult, bool, int, int]:
    """Run one validated Route B Python step with up to `max_heals` self-heal retries."""
    step_started = monotonic()
    container_triggered = False
    model_calls = 0
    python_runs = 0
    attempts: list[dict[str, object]] = []
    previous_candidate: Candidate | None = None
    last_failure: Failure | None = None

    for heal_idx in range(max_heals + 1):
        attempt_num = heal_idx + 1
        stage = "SELF_HEAL" if heal_idx > 0 else "CODEGEN"
        ctx = Context(
            run_id=step_run_id,
            datasets=[record.dataset for record in dataset_records],
            policy_id="m1",
            remaining_ms=max(1000, remaining_ms()),
            plan_retry_count=0,
            heal_count=heal_idx,
        )
        defs_payload = [dict(item) for item in business_definitions[:8]] if business_definitions else None
        if heal_idx == 0:
            request: CodegenIn | HealIn = CodegenIn(
                ctx=ctx, plan=validated_intent.intent, sdk_version="sandbox_py_v1",
                **({"business_definitions": defs_payload} if defs_payload else {}),
            )
        else:
            assert last_failure is not None
            request = HealIn(
                ctx=ctx,
                plan=validated_intent.intent,
                previous_candidate=previous_candidate,
                failure=last_failure,
                **({"business_definitions": defs_payload} if defs_payload else {}),
            )

        meta = get_model_metadata(codegen_provider, stage)
        reservation = None
        if guard is not None:
            reservation = guard.reserve_call(
                stage=stage,
                route="python",
                metadata=meta,
                estimated_input_tokens=estimate_tokens_upper_bound(request.model_dump_json()),
            )
        call_status = "failed"
        call_meta = meta
        try:
            with bind_call_deadline(deadline_monotonic):
                proposal = (
                    codegen_provider.generate_code(request)
                    if isinstance(request, CodegenIn)
                    else codegen_provider.heal_code(request)
                )
            model_calls += 1
            call_meta = consume_model_usage(codegen_provider, meta)
            call_status = "succeeded"
        except BudgetExhaustedError as exc:
            last_failure = make_failure(exc.code, stage, exc.hint)
            break
        except Exception as exc:
            last_failure = make_failure("PROVIDER_ERROR", stage, f"Codegen failed: {type(exc).__name__}")
            attempts.append({"attempt": attempt_num, "stage": stage, "error_code": last_failure.code})
            continue
        finally:
            if guard is not None and reservation is not None:
                guard.finalize_call(reservation, metadata=call_meta, status=call_status)

        try:
            candidate = Candidate.model_validate(
                proposal.model_dump() if isinstance(proposal, Candidate) else proposal
            )
            previous_candidate = candidate
            checked = check_python_candidate(candidate)
        except PythonShapeError as exc:
            last_failure = make_failure(exc.code, "CODEGEN", exc.hint)
            attempts.append({"attempt": attempt_num, "stage": "CODEGEN", "error_code": exc.code})
            continue
        except Exception:
            last_failure = make_failure("SCHEMA_INVALID", "CODEGEN", "Invalid Python candidate")
            attempts.append({"attempt": attempt_num, "stage": "CODEGEN", "error_code": "SCHEMA_INVALID"})
            continue

        try:
            py_outcome = run_python_candidate(
                executor,
                store,
                image_id,
                session_id=session_id,
                ctx=ctx,
                validated=validated_intent,
                profiles=profiles,
                candidate=candidate,
                checked=checked,
                attempt=attempt_num,
                dataset_records=dataset_records,
                inputs_root=inputs_root,
                authorized_python_approvals=authorized_python_approvals,
                deadline_monotonic=deadline_monotonic,
            )
            container_triggered = True
            python_runs += 1
        except PythonRunnerError as exc:
            container_triggered = container_triggered or exc.container_triggered
            if exc.container_triggered:
                python_runs += 1
            last_failure = Failure(code=exc.code, hint=exc.hint, digest=exc.error_fingerprint)
            attempts.append({"attempt": attempt_num, "stage": "SANDBOX_RUN", "error_code": exc.code})
            if not exc.retriable:
                break
            continue

        try:
            bundle = verify_and_publish_python(
                py_outcome,
                validated=validated_intent,
                dataset_records=dataset_records,
                inputs_root=inputs_root,
                published_root=step_published_root,
                store=store,
                attempt_logs=attempts,
                executor=executor,
                image_id=image_id,
                deadline_monotonic=deadline_monotonic,
                profiles=profiles,
                commit_publication=False,
            )
            if store.get_run(step_run_id) is not None:
                store.finish_run(step_run_id, "SUCCEEDED")
            out_kind, metrics, t_cols, t_rows, t_units, row_cnt = _extract_step_outputs(
                validated_intent.intent, py_outcome.outputs, col_labels,
            )
            step_status = "empty" if out_kind == "empty" else "completed"
            return (
                InvestigationStepResult(
                    step_index=step_index,
                    title=step_title,
                    rationale=step_rationale,
                    status=step_status,
                    route="python",
                    verification_level="sandbox_audited",
                    basis_text=_humanize_python_basis(validated_intent.intent, col_labels),
                    plan_sha256=bundle.manifest.plan_sha256,
                    output_kind=out_kind,
                    metrics=metrics,
                    table_columns=t_cols,
                    table_rows=t_rows,
                    table_units=t_units,
                    row_count=row_cnt,
                    elapsed_ms=max(1, int((monotonic() - step_started) * 1000)),
                ),
                container_triggered,
                model_calls,
                python_runs,
            )
        except VerificationError as exc:
            last_failure = make_failure(exc.code, "VERIFY", exc.hint)
            attempts.append({"attempt": attempt_num, "stage": "VERIFY", "error_code": exc.code})
            continue

    return (
        InvestigationStepResult(
            step_index=step_index,
            title=step_title,
            rationale=step_rationale,
            status="failed",
            route="python",
            verification_level="sandbox_audited",
            basis_text=_humanize_python_basis(validated_intent.intent, col_labels),
            elapsed_ms=max(1, int((monotonic() - step_started) * 1000)),
            error_code=last_failure.code if last_failure is not None else "EXEC_ERROR",
        ),
        container_triggered,
        model_calls,
        python_runs,
    )


def run_investigation(
    *,
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    session_id: str,
    run_id: str,
    question: str,
    dataset_records: Sequence[DatasetRecord],
    published_root: Path,
    inputs_root: Path | None = None,
    llm_client: OpenAICompatibleClient | None = None,
    llm_settings: LlmSettings | None = None,
    budget_config: BudgetConfig | None = None,
    recent_turns: Sequence[TurnMemory] = (),
    stage_event: Callable[[str, str, str, dict[str, Any]], None] | None = None,
    cancel: Event | None = None,
    deadline_monotonic: float | None = None,
    max_steps: int = _MAX_STEPS,
    step_proposer: Callable[[list[dict[str, Any]], int], dict[str, Any]] | None = None,
    codegen_provider: CodegenProvider | None = None,
    authorized_python_approvals: frozenset[str] = frozenset(),
    rag_excerpts: Sequence[Mapping[str, str]] = (),
    user_preferences: Mapping[str, Any] | None = None,
) -> InvestigationOutcome:
    """Execute a bounded multi-step investigation loop over verified DSL and authorized Python steps."""
    started = monotonic()
    emit = stage_event or (lambda *_args: None)
    container_triggered = False
    model_call_count = 0
    dsl_run_count = 0
    python_run_count = 0
    plan_retry_count = 0
    python_capable = codegen_provider is not None or bool(authorized_python_approvals)
    use_tools = (
        step_proposer is None
        and llm_settings is not None
        and llm_settings.use_tool_calling
    )
    normalized_excerpts = tuple(
        {"document_id": str(item["document_id"]), "text": str(item["text"])}
        for item in rag_excerpts[:8]
        if item.get("document_id") and item.get("text")
    )
    rag_source_ids = tuple(dict.fromkeys(item["document_id"] for item in normalized_excerpts))

    def _cancelled() -> bool:
        return cancel is not None and cancel.is_set()

    def _remaining_ms() -> int:
        if deadline_monotonic is None:
            return 120_000
        return max(0, int((deadline_monotonic - monotonic()) * 1000))

    # 1. Profile every authorized dataset (cached or via locked sandbox).
    emit("PROFILE", "enter", "running", {})
    profiles: dict[str, ProfileOut] = {}
    try:
        for record in dataset_records:
            if _cancelled():
                return InvestigationOutcome(
                    run_id=run_id,
                    failure=make_failure("CANCELLED", "PROFILE", "Run cancelled"),
                    failure_stage="PROFILE",
                )
            prof_res = run_profile_dataset(
                executor, store, image_id, session_id=session_id,
                dataset_id=record.dataset_id, dataset_version=record.version,
                inputs_root=inputs_root, deadline_monotonic=deadline_monotonic,
            )
            container_triggered = container_triggered or prof_res.container_triggered
            profiles[record.dataset_id] = prof_res.profile
    except ProfileExecutionError as exc:
        emit("PROFILE", "exit", "failed", {"reason_code": exc.code})
        return InvestigationOutcome(
            run_id=run_id,
            failure=make_failure(exc.code, "PROFILE", str(exc)),
            failure_stage="PROFILE",
            container_triggered=container_triggered,
        )
    emit("PROFILE", "exit", "completed", {})

    col_labels = _col_labels_for_profiles(profiles)
    all_profile_columns = [
        column for record in dataset_records for column in profiles[record.dataset_id].columns
    ]
    available_columns = project_columns_for_plan(all_profile_columns, question)
    multi_dataset = len(dataset_records) > 1

    datasets_meta = []
    for record in dataset_records:
        ds = record.dataset
        entry: dict[str, Any] = {"id": ds.id}
        if ds.sheet is not None:
            entry["sheet"] = ds.sheet
        if ds.published_at_column is not None:
            entry["published_at_column"] = ds.published_at_column
        if multi_dataset:
            entry["columns"] = [
                {
                    "id": col.id, "label": col.label, "kind": col.kind,
                    **({"date_range": [col.min_date, col.max_date]} if col.min_date and col.max_date else {}),
                }
                for col in available_columns if col.dataset_id == ds.id
            ]
        datasets_meta.append(entry)

    columns_meta = [
        {
            "id": col.id, "dataset_id": col.dataset_id, "label": col.label, "kind": col.kind,
            **({"date_range": [col.min_date, col.max_date]} if col.min_date and col.max_date else {}),
        }
        for col in available_columns
    ] if not multi_dataset else None

    effective_budget = budget_config
    if effective_budget is None and llm_settings is not None:
        effective_budget = build_budget_config(llm_settings)
    if effective_budget is not None:
        # Multi-step investigation needs room for up to max_steps + synthesis + retries
        # (UTF-8 byte upper-bound estimation is ~3x larger than actual token count for Chinese tables).
        effective_budget = BudgetConfig(
            max_call_input_tokens=max(effective_budget.max_call_input_tokens, 64_000),
            max_call_output_tokens=effective_budget.max_call_output_tokens,
            max_run_input_tokens=max(effective_budget.max_run_input_tokens, 400_000),
            max_run_output_tokens=max(effective_budget.max_run_output_tokens, 28_000),
            max_run_calls_dsl=max(effective_budget.max_run_calls_dsl, 20),
            max_run_calls_python=max(effective_budget.max_run_calls_python, 20),
            max_run_cost_usd=effective_budget.max_run_cost_usd,
            daily_max_calls=effective_budget.daily_max_calls,
            daily_max_cost_usd=effective_budget.daily_max_cost_usd,
            model_http_timeout_sec=effective_budget.model_http_timeout_sec,
            pricing=effective_budget.pricing,
            enforce_daily_for_unbilled=effective_budget.enforce_daily_for_unbilled,
        )
    guard = BudgetGuard(store, run_id=run_id, config=effective_budget) if effective_budget is not None else None
    model_alias = llm_settings.model if llm_settings is not None else "offline-investigator"

    def _call_model(
        messages: list[dict[str, Any]],
        call_index: int,
        *,
        force_conclude: bool = False,
    ) -> dict[str, Any]:
        nonlocal model_call_count
        if _cancelled():
            raise RuntimeError("CANCELLED")
        if step_proposer is not None:
            model_call_count += 1
            return step_proposer(messages, call_index)
        if llm_client is None or llm_settings is None:
            raise RuntimeError("Live LLM client is not configured for investigation")
        tools = build_investigator_tools(allow_python=python_capable) if use_tools else None
        tool_choice: str | dict[str, Any] | None = None
        if tools is not None:
            tool_choice = (
                {"type": "function", "function": {"name": "conclude_investigation"}}
                if force_conclude
                else "required"
            )
        serialized = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        metadata = ModelCallMetadata(
            provider=llm_settings.provider_name,
            model_alias=llm_settings.model,
            prompt_version="llm_investigate_v2" if use_tools else "llm_investigate_v1",
            schema_version="rfc_0_2",
            max_output_tokens=llm_settings.max_output_tokens,
            usage_source="estimated",
        )
        for _compat_attempt in range(2):
            reservation = None
            if guard is not None:
                reservation = guard.reserve_call(
                    stage="PLAN",
                    route="dsl",
                    metadata=metadata,
                    estimated_input_tokens=estimate_tokens_upper_bound(serialized),
                )
            call_status = "failed"
            call_meta = metadata
            try:
                with bind_call_deadline(deadline_monotonic):
                    response = llm_client.chat(
                        messages,
                        model=llm_settings.model,
                        max_tokens=llm_settings.max_output_tokens,
                        json_mode=True,
                        tools=tools,
                        tool_choice=tool_choice,
                        parallel_tool_calls=False if tools is not None else None,
                    )
                model_call_count += 1
                if response.usage is not None and response.usage.is_observed:
                    call_meta = ModelCallMetadata(
                        provider=metadata.provider,
                        model_alias=metadata.model_alias,
                        prompt_version=metadata.prompt_version,
                        schema_version=metadata.schema_version,
                        max_output_tokens=metadata.max_output_tokens,
                        input_tokens=response.usage.prompt_tokens,
                        output_tokens=response.usage.completion_tokens,
                        usage_source="provider",
                        cached_input_tokens=max(0, response.usage.prompt_cache_hit_tokens or 0),
                    )
                if response.tool_calls:
                    payload = tool_call_to_investigator_action(
                        response.tool_calls[0], finish_reason=response.finish_reason,
                    )
                else:
                    payload = response.json_object()
                call_status = "succeeded"
                return payload
            except LlmCompatRetryError:
                if _compat_attempt == 0:
                    continue
                raise
            finally:
                if guard is not None and reservation is not None:
                    guard.finalize_call(reservation, metadata=call_meta, status=call_status)
        raise LlmClientError("Exhausted compatibility retries for investigation model call")

    system_prompt = (
        _INVESTIGATOR_SYSTEM_PROMPT + _INVESTIGATOR_PYTHON_GUIDE
        if python_capable
        else _INVESTIGATOR_SYSTEM_PROMPT
    )
    step_tool_calls: list[tuple[str, str, dict[str, Any]]] = []

    def _build_messages(
        *,
        step_index: int,
        executed_steps: Sequence[InvestigationStepResult],
        retry_feedback: str | None = None,
        force_conclude: bool = False,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for turn in recent_turns[-3:]:
            messages.append({"role": "user", "content": turn.question})
            messages.append({"role": "assistant", "content": turn.summary or turn.status})

        comparisons = _compute_verified_comparisons(executed_steps)

        if use_tools:
            initial_state: dict[str, Any] = {
                "question": question,
                "datasets": datasets_meta,
                "max_steps": max_steps,
                "python_authorized": bool(authorized_python_approvals),
            }
            if columns_meta is not None:
                initial_state["available_columns"] = columns_meta
            if normalized_excerpts:
                initial_state["business_definitions"] = list(normalized_excerpts)
            if user_preferences:
                initial_state["user_preferences"] = dict(user_preferences)
            if python_capable:
                initial_state["python_invariants"] = list(REGISTERED_PYTHON_INVARIANTS)
                if authorized_python_approvals:
                    initial_state["python_approval_id"] = sorted(authorized_python_approvals)[0]
                else:
                    initial_state["python_approval_id"] = "python_approval_required"
            messages.append({"role": "user", "content": json.dumps(initial_state, ensure_ascii=False, separators=(",", ":"))})
            for idx, prev in enumerate(executed_steps):
                call_id, tool_name, call_args = (
                    step_tool_calls[idx]
                    if idx < len(step_tool_calls)
                    else (
                        f"call_step_{prev.step_index}",
                        "run_python_step" if prev.route == "python" else "run_dsl_step",
                        {"title": prev.title, "rationale": prev.rationale},
                    )
                )
                messages.append(format_assistant_tool_call_message(call_id, tool_name, call_args))
                obs = _format_step_observation(prev)
                if idx == len(executed_steps) - 1 and comparisons.notes:
                    obs_doc = json.loads(obs)
                    obs_doc["verified_comparisons"] = list(comparisons.notes)
                    obs = json.dumps(obs_doc, ensure_ascii=False, separators=(",", ":"))
                messages.append(format_tool_result_message(call_id, obs))
            if force_conclude or retry_feedback:
                follow: dict[str, Any] = {
                    "step_index": step_index,
                    "completed_steps": len([s for s in executed_steps if s.status != "failed"]),
                }
                if comparisons.notes:
                    follow["verified_comparisons"] = list(comparisons.notes)
                if force_conclude:
                    follow["instruction"] = _SYNTHESIS_ONLY_NOTE
                if retry_feedback:
                    follow["retry_feedback"] = retry_feedback
                messages.append({"role": "user", "content": json.dumps(follow, ensure_ascii=False, separators=(",", ":"))})
            return messages

        for prev in executed_steps:
            messages.append({
                "role": "assistant",
                "content": json.dumps(
                    {
                        "action": "python" if prev.route == "python" else "query",
                        "step_index": prev.step_index,
                        "title": prev.title,
                        "rationale": prev.rationale,
                    },
                    ensure_ascii=False, separators=(",", ":"),
                ),
            })
            messages.append({"role": "user", "content": f"Verified step {prev.step_index} result:\n{_format_step_observation(prev)}"})
        state_payload: dict[str, Any] = {
            "question": question,
            "datasets": datasets_meta,
            "step_index": step_index,
            "max_steps": max_steps,
            "completed_steps": len([s for s in executed_steps if s.status != "failed"]),
        }
        if columns_meta is not None:
            state_payload["available_columns"] = columns_meta
        if normalized_excerpts:
            state_payload["business_definitions"] = list(normalized_excerpts)
        if user_preferences:
            state_payload["user_preferences"] = dict(user_preferences)
        if python_capable:
            state_payload["python_invariants"] = list(REGISTERED_PYTHON_INVARIANTS)
            state_payload["python_authorized"] = bool(authorized_python_approvals)
            state_payload["python_approval_id"] = (
                sorted(authorized_python_approvals)[0]
                if authorized_python_approvals
                else "python_approval_required"
            )
        if comparisons.notes:
            state_payload["verified_comparisons"] = list(comparisons.notes)
        if force_conclude:
            state_payload["instruction"] = _SYNTHESIS_ONLY_NOTE
        if retry_feedback:
            state_payload["retry_feedback"] = retry_feedback
        messages.append({"role": "user", "content": json.dumps(state_payload, ensure_ascii=False, separators=(",", ":"))})
        return messages

    emit("INVESTIGATE", "enter", "running", {"max_steps": max_steps, "goal": question[:160]})
    executed_steps: list[InvestigationStepResult] = []
    conclusion_draft: dict[str, Any] | None = None

    for step_index in range(1, max_steps + 1):
        if _cancelled():
            return InvestigationOutcome(
                run_id=run_id, failure=make_failure("CANCELLED", "INVESTIGATE", "Run cancelled"),
                failure_stage="INVESTIGATE", container_triggered=container_triggered,
                model_call_count=model_call_count, dsl_run_count=dsl_run_count,
                python_run_count=python_run_count, plan_retry_count=plan_retry_count,
            )
        if _remaining_ms() <= 0:
            break

        retry_feedback: str | None = None
        step_plan: PlanOut | None = None
        step_python_intent: ValidatedPythonIntent | None = None
        step_title = f"分析步骤 {step_index}"
        step_rationale = "验证关键驱动因素"
        step_call_id = f"call_step_{step_index}"
        step_tool_name = "run_dsl_step"
        validated_plan = None

        step_run_id = f"inv_{run_id[-12:]}_{step_index}"
        for attempt in range(_MAX_STEP_RETRIES + 1):
            try:
                msgs = _build_messages(
                    step_index=step_index, executed_steps=executed_steps, retry_feedback=retry_feedback,
                )
                proposal = _call_model(msgs, step_index * 10 + attempt)
            except BudgetExhaustedError as exc:
                if executed_steps:
                    break
                emit("INVESTIGATE", "exit", "failed", {"reason_code": "BUDGET_EXHAUSTED"})
                return InvestigationOutcome(
                    run_id=run_id, failure=make_failure("BUDGET_EXHAUSTED", "INVESTIGATE", str(exc)),
                    failure_stage="INVESTIGATE", container_triggered=container_triggered,
                    model_call_count=model_call_count, dsl_run_count=dsl_run_count,
                    python_run_count=python_run_count, plan_retry_count=plan_retry_count,
                )
            except (LlmClientError, LlmOutputTruncatedError, LlmResponseFormatError) as exc:
                retry_feedback = f"Invalid tool/JSON response: {exc}. Call one valid tool with compact JSON arguments."
                plan_retry_count += 1
                continue
            except RuntimeError as exc:
                if str(exc) == "CANCELLED":
                    return InvestigationOutcome(
                        run_id=run_id, failure=make_failure("CANCELLED", "INVESTIGATE", "Run cancelled"),
                        failure_stage="INVESTIGATE", container_triggered=container_triggered,
                        model_call_count=model_call_count, dsl_run_count=dsl_run_count,
                        python_run_count=python_run_count, plan_retry_count=plan_retry_count,
                    )
                emit("INVESTIGATE", "exit", "failed", {"reason_code": "INFRA_ERROR"})
                return InvestigationOutcome(
                    run_id=run_id, failure=make_failure("INFRA_ERROR", "INVESTIGATE", str(exc)),
                    failure_stage="INVESTIGATE", container_triggered=container_triggered,
                    model_call_count=model_call_count, dsl_run_count=dsl_run_count,
                    python_run_count=python_run_count, plan_retry_count=plan_retry_count,
                )

            action = proposal.get("action")
            if isinstance(proposal.get("_tool_call_id"), str) and proposal["_tool_call_id"]:
                step_call_id = proposal["_tool_call_id"]
            if isinstance(proposal.get("_tool_name"), str) and proposal["_tool_name"]:
                step_tool_name = proposal["_tool_name"]

            if action == "conclude":
                if any(s.status != "failed" for s in executed_steps):
                    conclusion_draft = proposal
                    break
                retry_feedback = "You must run at least 1 verified query step before concluding."
                plan_retry_count += 1
                continue

            if action == "python":
                if not python_capable or codegen_provider is None:
                    retry_feedback = "Sandbox Python is unavailable in this mode; use run_dsl_step instead."
                    plan_retry_count += 1
                    continue
                if not authorized_python_approvals:
                    emit("INVESTIGATE", "exit", "failed", {"reason_code": "POLICY_DENIED"})
                    return InvestigationOutcome(
                        run_id=run_id,
                        failure=make_failure(
                            "POLICY_DENIED",
                            "INVESTIGATE",
                            "Python route requires explicit run-bound approval",
                        ),
                        failure_stage="INVESTIGATE",
                        container_triggered=container_triggered,
                        model_call_count=model_call_count,
                        dsl_run_count=dsl_run_count,
                        python_run_count=python_run_count,
                        plan_retry_count=plan_retry_count,
                    )
                raw_intent = proposal.get("intent")
                if not isinstance(raw_intent, dict):
                    retry_feedback = "run_python_step requires an 'intent' object with route='python', goal, outside_dsl_reason, approval_id, result, basis_card, invariants."
                    plan_retry_count += 1
                    continue
                step_title = str(proposal.get("title") or step_title).strip()[:160] or f"分析步骤 {step_index}"
                step_rationale = str(proposal.get("rationale") or step_rationale).strip()[:320] or "在沙箱 Python 中计算衍生指标"
                step_tool_name = "run_python_step"
                approval_id = sorted(authorized_python_approvals)[0]
                intent_copy = {**raw_intent, "route": "python", "approval_id": approval_id}
                try:
                    parsed_py, _ = parse_plan_proposal(
                        intent_copy, approval_id=approval_id, allow_table_overview=True,
                    )
                    if not isinstance(parsed_py, PythonIntent):
                        raise PlanValidationError("SCHEMA_INVALID", "run_python_step requires a valid route='python' intent")
                    if parsed_py.result.kind not in {"scalar", "table"}:
                        raise PlanValidationError("SCHEMA_INVALID", "Investigation Python steps must return kind='scalar' or 'table'")
                    ctx = Context(
                        run_id=step_run_id,
                        datasets=[record.dataset for record in dataset_records],
                        policy_id="m1",
                        remaining_ms=max(1000, _remaining_ms()),
                        plan_retry_count=attempt,
                        heal_count=0,
                    )
                    step_python_intent = validate_python_intent(
                        parsed_py,
                        ctx=ctx,
                        profiles=profiles,
                        authorized_python_approvals=authorized_python_approvals,
                    )
                    break
                except PlanValidationError as exc:
                    retry_feedback = (
                        safe_plan_feedback(exc.code, detail=exc.feedback)
                        if exc.feedback is not None
                        else f"{exc.code}: {exc.hint}"
                    )
                    plan_retry_count += 1
                    continue

            if action != "query" or not isinstance(proposal.get("plan"), dict):
                retry_feedback = 'Return {"action":"query","title":"...","rationale":"...","plan":{...}} or {"action":"conclude",...}.'
                plan_retry_count += 1
                continue

            step_title = str(proposal.get("title") or step_title).strip()[:160] or f"分析步骤 {step_index}"
            step_rationale = str(proposal.get("rationale") or step_rationale).strip()[:320] or "验证关键维度贡献"
            step_tool_name = "run_dsl_step"
            raw_plan = dict(proposal["plan"])
            try:
                parsed, _ = parse_plan_proposal(raw_plan, allow_table_overview=True)
                if not isinstance(parsed, PlanOut):
                    raise PlanValidationError("SCHEMA_INVALID", "Investigation step plan must use route='dsl'")
                ctx = Context(
                    run_id=step_run_id,
                    datasets=[record.dataset for record in dataset_records],
                    policy_id="m1",
                    remaining_ms=max(1000, _remaining_ms()),
                    plan_retry_count=attempt,
                    heal_count=0,
                )
                validated_plan = validate_plan(parsed, ctx=ctx, profiles=profiles)
                consistency_err = _validate_step_filter_consistency(step_title, parsed, profiles)
                if consistency_err is not None:
                    retry_feedback = consistency_err
                    plan_retry_count += 1
                    continue
                step_plan = parsed
                break
            except PlanValidationError as exc:
                retry_feedback = safe_plan_feedback(exc.code, detail=exc.feedback) if exc.feedback is not None else f"{exc.code}: {exc.hint}"
                plan_retry_count += 1
                continue

        if conclusion_draft is not None:
            break

        if step_python_intent is not None and codegen_provider is not None:
            emit("INVESTIGATE", "step_start", "running", {
                "step_index": step_index,
                "max_steps": max_steps,
                "title": step_title,
                "rationale": step_rationale,
                "route": "python",
            })
            step_result, step_container, step_model_calls, step_py_runs = _execute_python_investigation_step(
                executor=executor,
                store=store,
                image_id=image_id,
                session_id=session_id,
                step_run_id=step_run_id,
                step_index=step_index,
                step_title=step_title,
                step_rationale=step_rationale,
                validated_intent=step_python_intent,
                profiles=profiles,
                dataset_records=dataset_records,
                inputs_root=inputs_root,
                step_published_root=published_root / "_inv_steps",
                codegen_provider=codegen_provider,
                authorized_python_approvals=authorized_python_approvals,
                col_labels=col_labels,
                guard=guard,
                deadline_monotonic=deadline_monotonic,
                remaining_ms=_remaining_ms,
                business_definitions=normalized_excerpts,
            )
            container_triggered = container_triggered or step_container
            model_call_count += step_model_calls
            python_run_count += step_py_runs
            executed_steps.append(step_result)
            step_tool_calls.append((step_call_id, step_tool_name, {"title": step_title, "rationale": step_rationale}))
            emit(
                "INVESTIGATE",
                "step_done",
                "completed" if step_result.status != "failed" else "failed",
                step_result.model_dump(mode="json"),
            )
            continue

        if step_plan is None or validated_plan is None:
            failed_step = InvestigationStepResult(
                step_index=step_index,
                title=step_title,
                rationale=step_rationale,
                status="failed",
                basis_text="本步规划校验未通过，已跳过并尝试其他维度",
                error_code="SCHEMA_INVALID",
            )
            executed_steps.append(failed_step)
            step_tool_calls.append((step_call_id, step_tool_name, {"title": step_title, "rationale": step_rationale}))
            emit("INVESTIGATE", "step_done", "failed", failed_step.model_dump(mode="json"))
            continue

        # Execute verified DSL step in locked Docker sandbox!
        emit("INVESTIGATE", "step_start", "running", {
            "step_index": step_index,
            "max_steps": max_steps,
            "title": step_title,
            "rationale": step_rationale,
            "route": "dsl",
        })
        step_started = monotonic()
        try:
            ctx = Context(
                run_id=step_run_id,
                datasets=[record.dataset for record in dataset_records],
                policy_id="m1",
                remaining_ms=max(1000, _remaining_ms()),
                plan_retry_count=0,
                heal_count=0,
            )
            dsl_res = run_dsl_plan(
                executor, store, image_id, session_id=session_id, ctx=ctx,
                validated=validated_plan, profiles=profiles, dataset_records=dataset_records,
                inputs_root=inputs_root, deadline_monotonic=deadline_monotonic,
            )
            if store.get_run(step_run_id) is not None:
                store.finish_run(step_run_id, "SUCCEEDED")
            container_triggered = True
            dsl_run_count += 1
            out_kind, metrics, t_cols, t_rows, t_units, row_cnt = _extract_step_outputs(
                step_plan, dsl_res.outputs, col_labels,
            )
            step_status = "empty" if out_kind == "empty" else "completed"
            step_result = InvestigationStepResult(
                step_index=step_index,
                title=step_title,
                rationale=step_rationale,
                status=step_status,
                route="dsl",
                verification_level="verified_dsl",
                basis_text=_humanize_basis(step_plan, col_labels),
                plan_sha256=dsl_res.plan_sha256,
                output_kind=out_kind,
                metrics=metrics,
                table_columns=t_cols,
                table_rows=t_rows,
                table_units=t_units,
                row_count=row_cnt,
                elapsed_ms=max(1, int((monotonic() - step_started) * 1000)),
            )
        except DslRunnerError as exc:
            container_triggered = container_triggered or exc.container_triggered
            step_result = InvestigationStepResult(
                step_index=step_index,
                title=step_title,
                rationale=step_rationale,
                status="failed",
                route="dsl",
                verification_level="verified_dsl",
                basis_text=_humanize_basis(step_plan, col_labels),
                elapsed_ms=max(1, int((monotonic() - step_started) * 1000)),
                error_code=exc.code,
            )
        executed_steps.append(step_result)
        step_tool_calls.append((step_call_id, step_tool_name, {"title": step_title, "rationale": step_rationale}))
        emit("INVESTIGATE", "step_done", "completed" if step_result.status != "failed" else "failed", step_result.model_dump(mode="json"))

    succeeded_steps = [s for s in executed_steps if s.status != "failed"]
    if not succeeded_steps:
        emit("INVESTIGATE", "exit", "failed", {"reason_code": "SCHEMA_INVALID"})
        return InvestigationOutcome(
            run_id=run_id,
            failure=make_failure("SCHEMA_INVALID", "INVESTIGATE", "多步归因分析未能产出已验核步骤，请尝试更具体的指标或时间范围"),
            failure_stage="INVESTIGATE",
            container_triggered=container_triggered,
            model_call_count=model_call_count,
            dsl_run_count=dsl_run_count,
            python_run_count=python_run_count,
            plan_retry_count=plan_retry_count,
        )

    # Final synthesis call if loop hit max_steps without concluding
    if conclusion_draft is None and not _cancelled() and _remaining_ms() > 1000:
        emit("INVESTIGATE", "synthesize_start", "running", {"completed_steps": len(succeeded_steps)})
        try:
            synth_msgs = _build_messages(
                step_index=len(executed_steps) + 1, executed_steps=executed_steps, force_conclude=True,
            )
            candidate = _call_model(synth_msgs, 99, force_conclude=True)
            if isinstance(candidate, dict) and (candidate.get("action") == "conclude" or "summary" in candidate):
                conclusion_draft = candidate
        except Exception as exc:
            _LOG.warning("Final investigation synthesis call failed for %s: %s", run_id, exc)
            conclusion_draft = None

    total_elapsed_ms = max(1, int((monotonic() - started) * 1000))
    # Keep only verified steps in the published report when at least one step succeeded.
    published_steps = [
        step.model_copy(update={"step_index": idx})
        for idx, step in enumerate(succeeded_steps, 1)
    ]
    index_map = {orig.step_index: idx for idx, orig in enumerate(succeeded_steps, 1)}
    if isinstance(conclusion_draft, dict) and isinstance(conclusion_draft.get("findings"), list):
        remapped_findings = []
        for item in conclusion_draft["findings"]:
            if isinstance(item, dict):
                remapped = [index_map[i] for i in (item.get("evidence_steps") or []) if i in index_map]
                remapped_findings.append({**item, "evidence_steps": remapped})
        conclusion_draft = {**conclusion_draft, "findings": remapped_findings}
    report = _ground_conclusion(
        question,
        conclusion_draft,
        published_steps,
        model_alias=model_alias,
        total_elapsed_ms=total_elapsed_ms,
        profiles=profiles,
        rag_sources=rag_source_ids,
    )

    pub_dir = published_root / run_id
    pub_dir.mkdir(parents=True, exist_ok=True)
    pub_file = pub_dir / "investigation.json"
    pub_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    emit("INVESTIGATE", "exit", "completed", {
        "completed_steps": len(succeeded_steps),
        "total_steps": len(executed_steps),
        "headline": report.headline,
    })
    return InvestigationOutcome(
        run_id=run_id,
        report=report,
        container_triggered=container_triggered,
        model_call_count=model_call_count,
        dsl_run_count=dsl_run_count,
        python_run_count=python_run_count,
        plan_retry_count=plan_retry_count,
        published_path=pub_file,
    )
