"""Self-contained synthetic dataset and interactive eval cases (never touches benchmark/)."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvalCaseSpec:
    case_id: str
    category: str
    title: str
    question: str
    preset_pack: str | None = None
    authorize_python: bool = False
    preferences: dict[str, Any] | None = None
    kind: str = "single_turn"  # single_turn | investigation | brief_export | mcp_agent


@dataclass
class EvalCaseResult:
    case_id: str
    category: str
    title: str
    passed: bool
    duration_ms: float
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "title": self.title,
            "passed": self.passed,
            "duration_ms": round(self.duration_ms, 1),
            "checks": dict(self.checks),
            "details": dict(self.details),
            "error": self.error,
        }


DEFAULT_EVAL_CASES: tuple[EvalCaseSpec, ...] = (
    EvalCaseSpec(
        case_id="date_trunc_monthly_trend",
        category="dsl_time_series",
        title="原生 DSL date_trunc 按月趋势与口径命中",
        question="请按月统计2025年10月到2026年3月的净销售额趋势，输出按月份升序的趋势表",
        preset_pack="ecommerce_retail",
        kind="single_turn",
    ),
    EvalCaseSpec(
        case_id="semantic_layer_refund_rate",
        category="semantic_layer",
        title="业务语义层退款率公式注入与授权沙箱 Python 执行",
        question="各渠道的退款率分别是多少？请按退款率从高到低排序",
        preset_pack="ecommerce_retail",
        authorize_python=True,
        kind="single_turn",
    ),
    EvalCaseSpec(
        case_id="preference_memory_injection",
        category="workspace_preferences",
        title="跨会话偏好记忆持久化与零数据泄漏执行",
        question="统计各渠道总销售额排名",
        preferences={
            "default_unit_scale": "wan",
            "preferred_date_grain": "month",
            "default_exclude_refunded": True,
            "custom_notes": ["分析渠道销售表现时默认优先按渠道维度拆分并降序排列"],
        },
        kind="single_turn",
    ),
    EvalCaseSpec(
        case_id="phase2_hybrid_investigation",
        category="investigation_hitl",
        title="多步归因分析与未授权 Python HITL 拦截",
        question="2026年1月到3月净销售额和退款率为什么出现异常波动？请从渠道和品类维度深入归因并给出改进建议",
        preset_pack="ecommerce_retail",
        authorize_python=False,
        kind="investigation",
    ),
    EvalCaseSpec(
        case_id="brief_export_audit",
        category="brief_export",
        title="可审计 Markdown 与离线 HTML 简报导出",
        question="统计各品类的毛利总额并按降序排列",
        preset_pack="ecommerce_retail",
        kind="brief_export",
    ),
    EvalCaseSpec(
        case_id="extended_mcp_agent_flow",
        category="mcp_agent",
        title="扩展 Agent MCP 工具链（口径查询 -> DSL 执行 -> 简报导出）",
        question="按地区统计净销售额总额并按降序排列",
        preset_pack="ecommerce_retail",
        kind="mcp_agent",
    ),
)


def write_synthetic_eval_dataset(path: Path) -> Path:
    """Generate a deterministic 240-row omnichannel sales CSV (2025-10..2026-03) with a Q1 refund anomaly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = ("直播带货", "天猫旗舰", "微信小程序", "线下门店")
    categories = ("美妆", "个护", "家居", "数码配件")
    regions = ("华东", "华南", "华北", "西南")
    months = (
        date(2025, 10, 1),
        date(2025, 11, 1),
        date(2025, 12, 1),
        date(2026, 1, 1),
        date(2026, 2, 1),
        date(2026, 3, 1),
    )

    rows: list[dict[str, Any]] = []
    seq = 1
    for m_idx, month_start in enumerate(months):
        is_q1_2026 = month_start.year == 2026
        for day_offset in range(0, 20, 2):  # 10 dates per month -> 40 rows/month -> 240 rows total
            order_dt = month_start + timedelta(days=day_offset)
            for c_idx, channel in enumerate(channels):
                category = categories[(seq + c_idx) % len(categories)]
                region = regions[(seq + m_idx) % len(regions)]
                base_units = 8 + ((seq * 3 + c_idx * 5) % 18)
                unit_price = 120 + (c_idx * 35) + ((seq % 4) * 20)
                gmv = round(base_units * unit_price, 2)
                cost = round(gmv * (0.54 if category != "美妆" else 0.46), 2)

                # Deliberate Q1 2026 signal: 直播带货 + 美妆 refund spike
                if is_q1_2026 and channel == "直播带货" and category == "美妆":
                    order_status = "refunded"
                    refund_amount = round(gmv * 0.85, 2)
                elif is_q1_2026 and channel == "直播带货" and seq % 3 == 0:
                    order_status = "refunded"
                    refund_amount = round(gmv * 0.65, 2)
                elif seq % 19 == 0:
                    order_status = "refunded"
                    refund_amount = round(gmv * 0.5, 2)
                else:
                    order_status = "completed"
                    refund_amount = 0.0

                rows.append(
                    {
                        "order_id": f"EV{seq:05d}",
                        "order_date": order_dt.isoformat(),
                        "channel": channel,
                        "category": category,
                        "region": region,
                        "order_status": order_status,
                        "units": base_units,
                        "gmv": f"{gmv:.2f}",
                        "refund_amount": f"{refund_amount:.2f}",
                        "cost": f"{cost:.2f}",
                    }
                )
                seq += 1

    fieldnames = [
        "order_id",
        "order_date",
        "channel",
        "category",
        "region",
        "order_status",
        "units",
        "gmv",
        "refund_amount",
        "cost",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
