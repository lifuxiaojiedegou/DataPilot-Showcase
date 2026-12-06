"""Curated business metric presets and deterministic zero-LLM semantic matcher."""

from __future__ import annotations

import re
from collections.abc import Sequence
from unicodedata import normalize

from .schemas import MetricDefinition, SemanticPresetPack, metric_to_rag_excerpt

_BROAD_INVESTIGATION_CUES = re.compile(
    r"为什么|为何|原因|归因|诊断|全面分析|深度分析|盈利|经营|健康度|表现|指标|"
    r"\b(?:why|diagnos[ei]|deep dive|profitability|health|performance|kpi|metric)\b",
    re.IGNORECASE | re.ASCII,
)
_EN_TOKEN = re.compile(r"[a-z0-9][a-z0-9_.-]{1,31}", re.ASCII)

BUILTIN_PRESET_PACKS: tuple[SemanticPresetPack, ...] = (
    SemanticPresetPack(
        pack_id="ecommerce_retail",
        title="电商与全渠道零售口径",
        description="适用于包含订单金额、成本、退款状态、渠道与品类的零售/电商销售明细表。",
        metrics=[
            MetricDefinition(
                metric_id="biz.net_sales",
                name="净销售额",
                aliases=["有效销售额", "未退款销售额", "净GMV", "net sales", "net revenue"],
                formula="未退款订单的净成交金额之和（sum(net_amount)）",
                filters_hint="is_refunded = false（或排除已退款订单）",
                recommended_route="dsl",
                unit="CNY",
                notes="仅统计有效未退款订单；严禁将缺失金额以 0 填补。",
                scope="builtin",
            ),
            MetricDefinition(
                metric_id="biz.gross_margin",
                name="毛利率",
                aliases=["毛利占比", "毛利%", "gross margin", "gm%"],
                formula="(sum(net_amount) - sum(cost_amount)) / sum(net_amount)",
                filters_hint="默认统计未退款有效订单；若用户要求含退款口径则显式注明",
                recommended_route="python",
                unit="%",
                notes="聚合后再相除（加权毛利率），禁止对单笔毛利率做简单算术平均；分母为 0 返回 null。",
                scope="builtin",
            ),
            MetricDefinition(
                metric_id="biz.refund_rate",
                name="退款率",
                aliases=["退货率", "退单率", "refund rate"],
                formula="退款订单数 / 总订单数（或退款金额 / 总成交金额，按问题优先选用单量口径并披露）",
                filters_hint="分母包含全部订单（含退款与未退款）",
                recommended_route="python",
                unit="%",
                notes="分母为总订单数，必须同时在口径中注明是否按单量或金额计算。",
                scope="builtin",
            ),
            MetricDefinition(
                metric_id="biz.avg_order_value",
                name="客单价",
                aliases=["平均订单金额", "笔单价", "aov", "average order value"],
                formula="sum(net_amount) / count(有效订单)",
                filters_hint="is_refunded = false",
                recommended_route="dsl",
                unit="CNY",
                notes="按有效未退款订单的成交金额均值计算，排除空金额行。",
                scope="builtin",
            ),
            MetricDefinition(
                metric_id="biz.revenue_share",
                name="销售额占比",
                aliases=["营收占比", "渠道占比", "品类占比", "份额", "revenue share"],
                formula="分组销售额 / 总销售额",
                filters_hint="分子与分母使用完全一致的筛选条件",
                recommended_route="python",
                unit="%",
                notes="各分组占比之和应等于 100%（比例口径为 1.0）。",
                scope="builtin",
            ),
        ],
    ),
    SemanticPresetPack(
        pack_id="saas_operations",
        title="订阅制与运营效率口径",
        description="适用于订阅收入、留存、客户分层与运营效率类业务明细表。",
        metrics=[
            MetricDefinition(
                metric_id="ops.arpu",
                name="单客平均收入",
                aliases=["ARPU", "户均收入", "每客户收入"],
                formula="总有效收入 / 去重活跃客户数（sum(revenue) / count_distinct(customer_id)）",
                filters_hint="排除测试/已取消订单",
                recommended_route="python",
                unit="CNY",
                notes="分母为去重客户数而非订单数。",
                scope="builtin",
            ),
            MetricDefinition(
                metric_id="ops.churn_rate",
                name="流失率",
                aliases=["退订率", "客户流失率", "churn rate"],
                formula="流失客户数 / 期初活跃客户数",
                filters_hint="按同周期对比统计",
                recommended_route="python",
                unit="%",
                notes="期初活跃客户数为 0 时返回 null。",
                scope="builtin",
            ),
            MetricDefinition(
                metric_id="ops.fulfillment_rate",
                name="履约完成率",
                aliases=["成单率", "完成率", "fulfillment rate"],
                formula="已完成订单数 / 总下单数",
                filters_hint="总下单数含已取消/退款订单",
                recommended_route="python",
                unit="%",
                notes="须明确状态列中代表已完成的取值。",
                scope="builtin",
            ),
        ],
    ),
)

_PRESET_BY_ID: dict[str, SemanticPresetPack] = {pack.pack_id: pack for pack in BUILTIN_PRESET_PACKS}


def list_preset_packs() -> list[SemanticPresetPack]:
    return [pack.model_copy(deep=True) for pack in BUILTIN_PRESET_PACKS]


def get_preset_pack(pack_id: str) -> SemanticPresetPack | None:
    pack = _PRESET_BY_ID.get(pack_id)
    return pack.model_copy(deep=True) if pack is not None else None


def _norm(text: str) -> str:
    return normalize("NFKC", text).casefold().strip()


def _score_metric(question_norm: str, question_tokens: set[str], metric: MetricDefinition) -> int:
    score = 0
    candidates = [metric.name, metric.metric_id, *metric.aliases]
    for raw in candidates:
        term = _norm(raw)
        if not term:
            continue
        if term in question_norm:
            score = max(score, 100 + len(term))
            continue
        # Handle short core stems like "毛利" matching "毛利率" or "退款" matching "退款率"
        if len(term) >= 3 and term.endswith(("率", "额", "量", "数", "比")):
            stem = term[:-1]
            if len(stem) >= 2 and stem in question_norm:
                score = max(score, 60 + len(stem))
        # Match multi-word English aliases when all words appear in the question
        en_parts = set(_EN_TOKEN.findall(term))
        if len(en_parts) >= 2 and en_parts.issubset(question_tokens):
            score = max(score, 85 + len(term))
    return score


def match_semantic_metrics(
    question: str,
    metrics: Sequence[MetricDefinition],
    *,
    max_matches: int = 4,
    include_session_context_on_broad_query: bool = False,
) -> list[MetricDefinition]:
    """Deterministically match session semantic metrics relevant to a question."""
    if not metrics or max_matches <= 0:
        return []
    q_norm = _norm(question)
    q_tokens = set(_EN_TOKEN.findall(q_norm))
    scored: list[tuple[int, int, MetricDefinition]] = []
    for idx, metric in enumerate(metrics):
        score = _score_metric(q_norm, q_tokens, metric)
        if score > 0:
            scored.append((score, -idx, metric))
    if scored:
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:max_matches]]
    if include_session_context_on_broad_query and _BROAD_INVESTIGATION_CUES.search(question):
        return list(metrics[:max_matches])
    return []


def build_semantic_excerpts(
    question: str,
    metrics: Sequence[MetricDefinition],
    *,
    max_matches: int = 4,
    include_session_context_on_broad_query: bool = False,
) -> tuple[dict[str, str], ...]:
    matched = match_semantic_metrics(
        question,
        metrics,
        max_matches=max_matches,
        include_session_context_on_broad_query=include_session_context_on_broad_query,
    )
    return tuple(metric_to_rag_excerpt(item) for item in matched)


def merge_rag_excerpts(
    primary: Sequence[dict[str, str]],
    secondary: Sequence[dict[str, str]],
    *,
    limit: int = 8,
) -> tuple[dict[str, str], ...]:
    """Merge semantic excerpts and dictionary RAG excerpts without duplicates."""
    merged: list[dict[str, str]] = []
    seen: set[str] = set()
    for group in (primary, secondary):
        for item in group:
            doc_id = str(item.get("document_id", "")).strip()
            text = str(item.get("text", "")).strip()
            if not doc_id or not text or doc_id in seen:
                continue
            seen.add(doc_id)
            merged.append({"document_id": doc_id, "text": text})
            if len(merged) >= limit:
                return tuple(merged)
    return tuple(merged)
