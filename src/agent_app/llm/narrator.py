"""Post-publication natural-language narration with strict numerical grounding."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any, Literal

from agent_app.budget import (
    BudgetConfig,
    BudgetExhaustedError,
    BudgetGuard,
    CompatRetryableError,
    DeliveryUncertainError,
    ModelCallMetadata,
    TransportRetryableError,
    bind_call_deadline,
    estimate_tokens_upper_bound,
)
from agent_app.schemas import CompletedAnswer, ResultManifest
from agent_app.storage.db import RunStore
from agent_app.verify.verifier import VerifiedBundle

from .client import LlmClientError, OpenAICompatibleClient, contains_secret
from .config import LlmSettings, build_budget_config

_LOG = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "你是专业、自然的经营与财务数据分析助手。"
    "请根据下方已经验核发布的事实数据，用 2 到 3 句流畅、像真人分析师汇报一样的中文直接给出核心结论（如最高项、最低项、主要分布或整体走势）。"
    "严格红线：\n"
    "1) 只引用下方已验核数据中真实出现的数字，绝对禁止自行加总、做差、估算、调换对象归属或编造未给出的新数字；\n"
    "2) 保持原数值精度、对象归属与单位（比率/百分比类指标可按对应精度写为百分比）；\n"
    "3) 引用图表或数据中的日期时请写完整 YYYY-MM-DD 格式（不要缩写为“3月10日”或“1月到3月”）；\n"
    "4) 使用可读业务列名，不要输出 c01/c05 等内部列编号，也不要复述“验证级别 verified_dsl”“筛选条件为无”等系统日志句；\n"
    "5) 只返回 JSON：{\"summary\": \"...\"}，不要输出多余键或 Markdown。"
)

_COL_ID_RE = re.compile(r"(?<![A-Za-z0-9_])(c\d{2,})(?![A-Za-z0-9_])")


def _humanize_column_ids(text: str, column_labels: Mapping[str, str] | None) -> str:
    if not column_labels or not text:
        return text
    return _COL_ID_RE.sub(lambda match: column_labels.get(match.group(1), match.group(1)), text)


def _humanize_basis_card(basis: dict[str, Any], column_labels: Mapping[str, str] | None) -> dict[str, Any]:
    if not column_labels:
        return basis
    cloned = dict(basis)
    if isinstance(cloned.get("filters"), list):
        cloned["filters"] = [
            {
                **item,
                "column_id": column_labels.get(item.get("column_id", ""), item.get("column_id")),
            }
            if isinstance(item, dict) else item
            for item in cloned["filters"]
        ]
    return cloned

_CITATION_RE = re.compile(r"\[\d+\]")
_IDENT_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:c\d{2}|Q[1-4]|M[1-4]|v\d+|20\d{2}Q[1-4]|run_[a-f0-9]+)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?![A-Za-z0-9_])")
_MALFORMED_EXP_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?[eE](?![+\-]?\d+(?![A-Za-z0-9_]))")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<sign>[+\-\u2212\uff0d])?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<exp>[eE][+\-]?\d+)?"
    r"(?P<trailing>[A-Za-z0-9_]*)?"
)
_UNIT_AFTER_RE = re.compile(
    r"^\s*"
    r"(?P<mult>万亿|萬億|千亿|千億|仟亿|仟億|百亿|百億|佰亿|佰億|十亿|十億|拾亿|拾億|"
    r"千万|千萬|仟万|仟萬|百万|百萬|佰万|佰萬|十万|十萬|拾万|拾萬|"
    r"万|萬|亿|億|千|仟|百|佰|兆|拾)?"
    r"\s*"
    r"(?P<unit>%|％|‰|百分点|bps|bp|人民币|人民幣|美元|美金|港元|港幣|欧元|歐元|英镑|英鎊|"
    r"元|圓|块|塊|CNY|USD|HKD|EUR|GBP|倍)?",
    re.IGNORECASE,
)
_UNSUPPORTED_SCALE_AFTER_RE = re.compile(r"^\s*(?:[京垓杼穰沟涧正载成折厘毫]|分之|[/／])")
_PREFIX_CURRENCY_RE = re.compile(r"(US\$|HK\$|¥|￥|\$|€|£)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")
_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?；;，,、：\n]+")
_METRIC_LIST_SPLIT_RE = re.compile(r"以及|[和与及、，,]")
_METADATA_SUFFIX_RE = re.compile(r"^\s*(?:年|月|日|季度|个(?:品类|类别|城市|地区)|行(?:结果|数据))")
_COUNT_SUFFIX_RE = re.compile(r"^\s*(?:笔|单(?![位笔])|条|行|件|家)")
_PARENTHETICAL_METRIC_RE = re.compile(r"\s*[（(]([^（）()]+)[）)]")
_NON_REFUND_FILTER_RE = re.compile(r"(?:未|非)(?:退款|退单)")
_HAS_ENTITY_CHAR_RE = re.compile(r"[A-Za-z\u4e00-\u9fff]")

_RATIO_UNITS = frozenset({"ratio", "proportion", "rate"})
_PERCENT_UNITS = frozenset({"percent", "pct", "%"})
_COUNT_UNITS = frozenset({"count", "rows", "orders", "units", "items"})
_RATIO_FIELD_HINTS = (
    "margin", "rate", "ratio", "pct", "percent", "yield", "roe", "roa", "return",
    "growth", "share", "drawdown", "volatility", "sharpe",
)
_COUNT_FIELD_HINTS = ("row_count", "order_count", "count", "units_sold", "qty", "quantity")
_FIELD_TOKEN_ALIASES: dict[str, tuple[str, ...]] = {
    "mean": ("均值", "平均值", "平均", "均价", "mean", "average", "avg"),
    "avg": ("均值", "平均值", "平均", "均价", "mean", "average", "avg"),
    "average": ("均值", "平均值", "平均", "均价", "mean", "average", "avg"),
    "median": ("中位数", "中位值", "中位", "median", "p50"),
    "p50": ("中位数", "中位值", "中位", "median", "p50"),
    "min": ("最小值", "最低", "最小", "min", "minimum"),
    "minimum": ("最小值", "最低", "最小", "min", "minimum"),
    "max": ("最大值", "最高", "最大", "max", "maximum"),
    "maximum": ("最大值", "最高", "最大", "max", "maximum"),
    "quantile": ("分位数", "分位", "quantile", "percentile"),
    "percentile": ("分位数", "分位", "quantile", "percentile"),
    "sum": ("总计", "合计", "总和", "sum", "total"),
    "total": ("总计", "合计", "总和", "sum", "total"),
    "revenue": ("净营收", "营收", "收入", "销售额", "revenue"),
    "sales": ("销售额", "sales"),
    "amount": ("金额", "销售额", "amount"),
    "cost": ("成本", "cost"),
    "profit": ("净利润", "毛利润", "毛利", "利润", "profit"),
    "margin": ("利润率", "margin"),
    "count": ("订单数", "订单量", "单数", "笔数", "行数", "条数", "家数", "数量", "count"),
    "units": ("销量", "销售量", "件数", "units"),
    "qty": ("数量", "件数", "销量", "qty", "quantity"),
    "quantity": ("数量", "件数", "销量", "qty", "quantity"),
    "roe": ("净资产收益率", "roe"),
    "roa": ("总资产收益率", "roa"),
    "sharpe": ("夏普比率", "夏普", "sharpe"),
    "volatility": ("波动率", "volatility"),
    "drawdown": ("最大回撤", "回撤", "drawdown"),
    "cagr": ("复合年化增长率", "年化增长率", "cagr"),
    "yoy": ("同比增长率", "同比", "yoy"),
    "qoq": ("环比增长率", "环比", "qoq"),
    "return": ("收益率", "回报率", "return"),
    "nav": ("单位净值", "净值", "nav"),
    "price": ("单价", "价格", "price"),
    "refund": ("退款", "退单", "refund"),
    "refunded": ("退款", "退单", "refund"),
}
_TOTAL_DOMAIN_ALIASES = {
    "revenue": ("总营收", "总收入"),
    "amount": ("总金额", "总额"),
    "sales": ("总销售额",),
    "cost": ("总成本",),
    "units": ("总销量",),
}
_KNOWN_FIELD_ALIASES = frozenset(
    alias
    for aliases in (*_FIELD_TOKEN_ALIASES.values(), *_TOTAL_DOMAIN_ALIASES.values())
    for alias in aliases
) | {"毛利率", "净利率", "净利润率"}
_CURRENCY_ALIASES = {
    "元": "CNY",
    "圓": "CNY",
    "块": "CNY",
    "塊": "CNY",
    "人民币": "CNY",
    "人民幣": "CNY",
    "cny": "CNY",
    "¥": "CNY",
    "￥": "CNY",
    "usd": "USD",
    "美元": "USD",
    "美金": "USD",
    "$": "USD",
    "us$": "USD",
    "hkd": "HKD",
    "港元": "HKD",
    "港幣": "HKD",
    "hk$": "HKD",
    "eur": "EUR",
    "欧元": "EUR",
    "歐元": "EUR",
    "€": "EUR",
    "gbp": "GBP",
    "英镑": "GBP",
    "英鎊": "GBP",
    "£": "GBP",
}
_MAGNITUDE_MULTIPLIERS: dict[str, tuple[Decimal, int]] = {
    "拾": (Decimal("10"), 1),
    "百": (Decimal("100"), 2),
    "佰": (Decimal("100"), 2),
    "千": (Decimal("1000"), 3),
    "仟": (Decimal("1000"), 3),
    "k": (Decimal("1000"), 3),
    "万": (Decimal("10000"), 4),
    "萬": (Decimal("10000"), 4),
    "十万": (Decimal("100000"), 5),
    "十萬": (Decimal("100000"), 5),
    "拾万": (Decimal("100000"), 5),
    "拾萬": (Decimal("100000"), 5),
    "百万": (Decimal("1000000"), 6),
    "百萬": (Decimal("1000000"), 6),
    "佰万": (Decimal("1000000"), 6),
    "佰萬": (Decimal("1000000"), 6),
    "m": (Decimal("1000000"), 6),
    "千万": (Decimal("10000000"), 7),
    "千萬": (Decimal("10000000"), 7),
    "仟万": (Decimal("10000000"), 7),
    "仟萬": (Decimal("10000000"), 7),
    "亿": (Decimal("100000000"), 8),
    "億": (Decimal("100000000"), 8),
    "十亿": (Decimal("1000000000"), 9),
    "十億": (Decimal("1000000000"), 9),
    "拾亿": (Decimal("1000000000"), 9),
    "拾億": (Decimal("1000000000"), 9),
    "b": (Decimal("1000000000"), 9),
    "g": (Decimal("1000000000"), 9),
    "百亿": (Decimal("10000000000"), 10),
    "百億": (Decimal("10000000000"), 10),
    "佰亿": (Decimal("10000000000"), 10),
    "佰億": (Decimal("10000000000"), 10),
    "千亿": (Decimal("100000000000"), 11),
    "千億": (Decimal("100000000000"), 11),
    "仟亿": (Decimal("100000000000"), 11),
    "仟億": (Decimal("100000000000"), 11),
    "万亿": (Decimal("1000000000000"), 12),
    "萬億": (Decimal("1000000000000"), 12),
    "兆": (Decimal("1000000000000"), 12),
    "t": (Decimal("1000000000000"), 12),
}
_ALLOWED_TRAILING_LETTERS = frozenset({"k", "m", "b", "g", "t", "cny", "usd", "hkd", "eur", "gbp", "bp", "bps"})


@dataclass(frozen=True)
class NarrationResult:
    text: str
    model: str
    grounded: bool
    created_at_utc: str

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "model": self.model,
            "grounded": self.grounded,
            "created_at_utc": self.created_at_utc,
        }


@dataclass
class _TypedNumbers:
    plain: set[Decimal] = field(default_factory=set)
    counts: set[Decimal] = field(default_factory=set)
    currency_eligible: set[Decimal] = field(default_factory=set)
    percent: set[Decimal] = field(default_factory=set)
    by_currency: dict[str, set[Decimal]] = field(default_factory=dict)
    untyped_currency_eligible: set[Decimal] = field(default_factory=set)

    def add_plain(
        self,
        val: Decimal,
        *,
        currency: str | None = None,
        ratio_only: bool = False,
        count_only: bool = False,
    ) -> None:
        self.plain.add(val)
        if count_only:
            self.counts.add(val)
        if not ratio_only and not count_only:
            self.currency_eligible.add(val)
            if currency:
                self.by_currency.setdefault(currency, set()).add(val)
            else:
                self.untyped_currency_eligible.add(val)

    def add_percent(self, pct_val: Decimal) -> None:
        self.percent.add(pct_val)

    def merge_from(self, other: _TypedNumbers) -> None:
        self.plain.update(other.plain)
        self.counts.update(other.counts)
        self.currency_eligible.update(other.currency_eligible)
        self.percent.update(other.percent)
        self.untyped_currency_eligible.update(other.untyped_currency_eligible)
        for cur, vals in other.by_currency.items():
            self.by_currency.setdefault(cur, set()).update(vals)


@dataclass
class _FactBank:
    all_facts: _TypedNumbers = field(default_factory=_TypedNumbers)
    global_meta: _TypedNumbers = field(default_factory=_TypedNumbers)
    entities: dict[str, _TypedNumbers] = field(default_factory=dict)
    entity_fields: dict[tuple[str, str], _TypedNumbers] = field(default_factory=dict)
    global_fields: dict[str, _TypedNumbers] = field(default_factory=dict)
    scalar_fields: set[str] = field(default_factory=set)
    field_aliases: dict[str, set[str]] = field(default_factory=dict)
    citations: set[str] = field(default_factory=set)
    identifiers: set[str] = field(default_factory=set)

    def entity_bucket(self, label: str) -> _TypedNumbers:
        key = label.strip().casefold()
        bucket = self.entities.get(key)
        if bucket is None:
            bucket = _TypedNumbers()
            self.entities[key] = bucket
        return bucket

    def entity_field_bucket(self, label: str, field_name: str) -> _TypedNumbers:
        key = (label.strip().casefold(), field_name.strip().casefold())
        bucket = self.entity_fields.get(key)
        if bucket is None:
            bucket = _TypedNumbers()
            self.entity_fields[key] = bucket
        return bucket

    def global_field_bucket(self, field_name: str) -> _TypedNumbers:
        key = field_name.strip().casefold()
        bucket = self.global_fields.get(key)
        if bucket is None:
            bucket = _TypedNumbers()
            self.global_fields[key] = bucket
        return bucket

    def register_field_aliases(self, field_name: str) -> None:
        fkey = field_name.strip().casefold()
        if not fkey:
            return
        self.field_aliases.setdefault(fkey, set()).add(fkey)
        tokens = set(re.findall(r"[a-z]+[0-9]*", fkey))
        if tokens & {"row", "rows", "order", "orders"}:
            tokens.add("count")
        if "margin" in tokens:
            aliases = ("净利率", "净利润率") if "net" in tokens else ("毛利率",)
            for alias in aliases:
                self.field_aliases.setdefault(alias, set()).add(fkey)
        for tok in tokens:
            for alias in _FIELD_TOKEN_ALIASES.get(tok, ()):
                self.field_aliases.setdefault(alias, set()).add(fkey)
            if tokens & {"sum", "total"}:
                for alias in _TOTAL_DOMAIN_ALIASES.get(tok, ()):
                    self.field_aliases.setdefault(alias, set()).add(fkey)


@dataclass(frozen=True)
class _ParsedToken:
    start: int
    end: int
    val: Decimal
    tolerance: Decimal
    kind: Literal["percent", "currency", "plain"]
    currency: str | None = None


def _to_decimal(raw: str) -> Decimal | None:
    try:
        cleaned = raw.replace(",", "").replace("\u2212", "-").replace("\uff0d", "-")
        val = Decimal(cleaned)
    except InvalidOperation:
        return None
    return val if val.is_finite() else None


def _is_ratio_field_name(name: str | None) -> bool:
    if not name:
        return False
    lowered = name.lower()
    return any(hint in lowered for hint in _RATIO_FIELD_HINTS)


def _is_count_field_name(name: str | None) -> bool:
    if not name:
        return False
    lowered = name.lower()
    return any(lowered == hint or lowered.endswith("_" + hint) for hint in _COUNT_FIELD_HINTS)


def _normalize_currency(raw: str | None) -> str | None:
    if not raw:
        return None
    return _CURRENCY_ALIASES.get(raw.strip().lower())


def _is_entity_label(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text or len(text) > 64:
        return False
    return bool(_HAS_ENTITY_CHAR_RE.search(text))


def _collect_typed_number(
    raw_val: Any,
    target: _TypedNumbers,
    *,
    unit: str | None = None,
    currency: str | None = None,
    field_name: str | None = None,
    bank: _FactBank | None = None,
) -> None:
    if raw_val is None or isinstance(raw_val, bool):
        return
    if isinstance(raw_val, (int, float, Decimal)):
        val = _to_decimal(str(raw_val))
    elif isinstance(raw_val, str):
        stripped = raw_val.strip()
        if not stripped:
            return
        val = _to_decimal(stripped)
        if val is None:
            _collect_numbers_from_text(stripped, target, bank=bank)
            return
    else:
        return
    if val is None:
        return

    norm_unit = (unit or "").strip().lower()
    norm_currency = _normalize_currency(currency) or _normalize_currency(unit)
    if norm_unit in _PERCENT_UNITS:
        target.add_percent(val)
        return
    if norm_unit in _RATIO_UNITS:
        target.add_plain(val, ratio_only=True)
        target.add_percent(val * Decimal(100))
        return
    if norm_unit in _COUNT_UNITS or (not norm_unit and norm_currency is None and _is_count_field_name(field_name)):
        target.add_plain(val, count_only=True)
        return
    if not norm_unit and norm_currency is None and _is_ratio_field_name(field_name) and abs(val) <= Decimal(10):
        target.add_plain(val, ratio_only=True)
        target.add_percent(val * Decimal(100))
        return
    target.add_plain(val, currency=norm_currency)


def _collect_numbers_from_text(
    text: str,
    target: _TypedNumbers,
    *,
    bank: _FactBank | None = None,
) -> None:
    if bank is not None:
        for match in _CITATION_RE.finditer(text):
            bank.citations.add(match.group(0))
        for match in _IDENT_TOKEN_RE.finditer(text):
            bank.identifiers.add(match.group(0).lower())

    working = _CITATION_RE.sub(" ", text)
    working = _IDENT_TOKEN_RE.sub(" ", working)

    def _consume_date(match: re.Match[str]) -> str:
        for grp in match.groups():
            val = _to_decimal(grp)
            if val is not None:
                target.add_plain(val, count_only=True)
        return " "

    working = _ISO_DATE_RE.sub(_consume_date, working)

    for match in _NUMBER_TOKEN_RE.finditer(working):
        trailing = match.group("trailing") or ""
        trailing_lower = trailing.lower()
        if trailing and trailing_lower not in _ALLOWED_TRAILING_LETTERS:
            continue
        sign = match.group("sign") or ""
        num = match.group("num")
        exp = match.group("exp") or ""
        val = _to_decimal(f"{sign}{num}{exp}")
        if val is None:
            continue
        after = working[match.end() :]
        prefix_text = working[max(0, match.start() - 6) : match.start()]
        prefix_cur_match = _PREFIX_CURRENCY_RE.search(prefix_text)
        prefix_currency = _normalize_currency(prefix_cur_match.group(1)) if prefix_cur_match else None

        if trailing_lower in {"k", "m", "b", "g", "t"}:
            val = val * _MAGNITUDE_MULTIPLIERS[trailing_lower][0]
            target.add_plain(val, currency=prefix_currency)
            continue
        if trailing_lower in {"cny", "usd", "hkd", "eur", "gbp"}:
            target.add_plain(val, currency=trailing_lower.upper())
            continue
        if trailing_lower in {"bp", "bps"}:
            target.add_percent(val / Decimal(100))
            continue

        unit_match = _UNIT_AFTER_RE.match(after)
        mult_token = (unit_match.group("mult") or "") if unit_match else ""
        unit_token = (unit_match.group("unit") or "") if unit_match else ""
        if mult_token in _MAGNITUDE_MULTIPLIERS:
            val = val * _MAGNITUDE_MULTIPLIERS[mult_token][0]
        unit_lower = unit_token.lower()
        if unit_lower in {"%", "％", "百分点"} or prefix_text.strip().endswith("百分之"):
            target.add_percent(val)
        elif unit_lower == "‰":
            target.add_percent(val / Decimal(10))
        elif unit_lower in {"bp", "bps"}:
            target.add_percent(val / Decimal(100))
        else:
            target.add_plain(val, currency=_normalize_currency(unit_token) or prefix_currency)


def _collect_generic(value: Any, target: _TypedNumbers, *, bank: _FactBank | None = None) -> None:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, float, Decimal)):
        _collect_typed_number(value, target, bank=bank)
        return
    if isinstance(value, str):
        _collect_numbers_from_text(value, target, bank=bank)
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_generic(item, target, bank=bank)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _collect_generic(item, target, bank=bank)


def _find_entity_mentions(text: str, entity_keys: list[str]) -> list[tuple[int, int, str]]:
    """Find non-overlapping mentions of known entity keys (longest match first)."""
    occupied = [False] * len(text)
    mentions: list[tuple[int, int, str]] = []
    for key in entity_keys:
        pattern = re.escape(key)
        if key[0].isascii() and (key[0].isalnum() or key[0] == "_"):
            pattern = r"(?<![A-Za-z0-9_])" + pattern
        if key[-1].isascii() and (key[-1].isalnum() or key[-1] == "_"):
            pattern += r"(?![A-Za-z0-9_])"
        for match in re.finditer(pattern, text, re.IGNORECASE):
            start, end = match.span()
            if not any(occupied[start:end]):
                occupied[start:end] = [True] * (end - start)
                mentions.append((start, end, key))
    mentions.sort(key=lambda item: item[0])
    return mentions


def _build_fact_bank(verified_context: dict[str, Any]) -> _FactBank:
    bank = _FactBank()

    # 1. Build structured entity-bound facts from table_preview / points_preview FIRST.
    table_preview = verified_context.get("table_preview")
    if isinstance(table_preview, dict):
        if table_preview.get("total_rows") is not None:
            _collect_typed_number(table_preview.get("total_rows"), bank.global_meta, unit="count", bank=bank)
        raw_columns = table_preview.get("columns") if isinstance(table_preview.get("columns"), dict) else {}
        raw_units = table_preview.get("units") if isinstance(table_preview.get("units"), dict) else {}
        key_cols = [c for c in (table_preview.get("key_columns") or ()) if isinstance(c, str)]
        for name, column in raw_columns.items():
            if isinstance(column, dict) and column.get("type") in {"decimal", "number", "integer"}:
                bank.register_field_aliases(name)

        for row in table_preview.get("rows_preview") or ():
            if not isinstance(row, dict):
                continue
            labels = [str(row[c]).strip() for c in key_cols if c in row and _is_entity_label(row[c])]
            if not labels:
                labels = [str(v).strip() for v in row.values() if _is_entity_label(v)]
            row_facts = _TypedNumbers()
            for col_name, cell in row.items():
                col_meta = raw_columns.get(col_name) if isinstance(raw_columns.get(col_name), dict) else {}
                col_unit = col_meta.get("unit") or raw_units.get(col_name)
                col_unit_str = col_unit if isinstance(col_unit, str) else None
                cell_facts = _TypedNumbers()
                _collect_typed_number(cell, cell_facts, unit=col_unit_str, field_name=col_name, bank=bank)
                row_facts.merge_from(cell_facts)
                if cell_facts.plain or cell_facts.percent:
                    bank.register_field_aliases(col_name)
                    bank.global_field_bucket(col_name).merge_from(cell_facts)
                    for label in labels:
                        bank.entity_field_bucket(label, col_name).merge_from(cell_facts)
            bank.all_facts.merge_from(row_facts)
            for label in labels:
                bank.entity_bucket(label).merge_from(row_facts)

        chart_unit = table_preview.get("unit") if isinstance(table_preview.get("unit"), str) else None
        x_col = table_preview.get("x") if isinstance(table_preview.get("x"), str) else None
        y_col = table_preview.get("y") if isinstance(table_preview.get("y"), str) else None
        for point in table_preview.get("points_preview") or ():
            if not isinstance(point, dict):
                continue
            labels = []
            if x_col and x_col in point and _is_entity_label(point[x_col]):
                labels.append(str(point[x_col]).strip())
            else:
                labels = [str(v).strip() for v in point.values() if _is_entity_label(v)]
            pt_facts = _TypedNumbers()
            for key, cell in point.items():
                unit_for_key = chart_unit if key == y_col else None
                cell_facts = _TypedNumbers()
                _collect_typed_number(cell, cell_facts, unit=unit_for_key, field_name=key, bank=bank)
                pt_facts.merge_from(cell_facts)
                if cell_facts.plain or cell_facts.percent:
                    bank.register_field_aliases(key)
                    bank.global_field_bucket(key).merge_from(cell_facts)
                    for label in labels:
                        bank.entity_field_bucket(label, key).merge_from(cell_facts)
            bank.all_facts.merge_from(pt_facts)
            for label in labels:
                bank.entity_bucket(label).merge_from(pt_facts)

    # 2. Scalar manifest metrics -> global_meta, global_fields & all_facts.
    for metric in verified_context.get("metrics") or ():
        if not isinstance(metric, dict):
            continue
        metric_id = metric.get("metric_id") if isinstance(metric.get("metric_id"), str) else None
        unit = metric.get("unit") if isinstance(metric.get("unit"), str) else None
        currency = metric.get("currency") if isinstance(metric.get("currency"), str) else None
        metric_facts = _TypedNumbers()
        if metric.get("canonical_value") is not None:
            _collect_typed_number(
                metric.get("canonical_value"), metric_facts, unit=unit, currency=currency,
                field_name=metric_id, bank=bank,
            )
        elif metric.get("value") is not None:
            _collect_typed_number(
                metric.get("value"), metric_facts, unit=unit, currency=currency,
                field_name=metric_id, bank=bank,
            )
        bank.global_meta.merge_from(metric_facts)
        if metric_id:
            bank.register_field_aliases(metric_id)
            if metric_id.casefold() not in bank.global_fields:
                bank.scalar_fields.add(metric_id.casefold())
            bank.global_field_bucket(metric_id).merge_from(metric_facts)
        if metric.get("row_count") is not None:
            _collect_typed_number(metric.get("row_count"), bank.global_meta, unit="count", bank=bank)
        if isinstance(metric.get("period"), str):
            _collect_numbers_from_text(metric["period"], bank.global_meta, bank=bank)

    # 3. Basis card -> global_meta & all_facts.
    basis_card = verified_context.get("basis_card")
    if basis_card is not None:
        _collect_generic(basis_card, bank.global_meta, bank=bank)

    # 4. Verified blocks: extract citations/identifiers always; route entity-scoped clauses to entity buckets
    #    so row-specific values in verified_blocks cannot leak into global_meta and mask swaps.
    sorted_entity_keys = sorted(bank.entities.keys(), key=len, reverse=True)
    for block in verified_context.get("verified_blocks") or ():
        if not isinstance(block, str):
            continue
        for match in _CITATION_RE.finditer(block):
            bank.citations.add(match.group(0))
        for match in _IDENT_TOKEN_RE.finditer(block):
            bank.identifiers.add(match.group(0).lower())
        for clause in _CLAUSE_SPLIT_RE.split(block):
            if not clause.strip():
                continue
            mentions = _find_entity_mentions(clause, sorted_entity_keys)
            if not mentions:
                _collect_numbers_from_text(clause, bank.global_meta, bank=bank)
            elif len(mentions) == 1:
                clause_facts = _TypedNumbers()
                _collect_numbers_from_text(clause, clause_facts, bank=bank)
                bank.entity_bucket(mentions[0][2]).merge_from(clause_facts)
                bank.all_facts.merge_from(clause_facts)
            else:
                _collect_numbers_from_text(clause, bank.all_facts, bank=bank)

    bank.all_facts.merge_from(bank.global_meta)
    # The retail fixtures use amount_cny for the revenue measure. Prefer a named
    # revenue field when one exists.
    for alias in (*_FIELD_TOKEN_ALIASES["revenue"], *_TOTAL_DOMAIN_ALIASES["revenue"]):
        if alias not in bank.field_aliases:
            amount_fields = {"total_amount_cny"} if alias in _TOTAL_DOMAIN_ALIASES["revenue"] else {
                "amount_cny", "total_amount_cny",
            }
            bank.field_aliases[alias] = amount_fields & bank.global_fields.keys()
    return bank


def _matches_allowed(value: Decimal, tolerance: Decimal, allowed: set[Decimal]) -> bool:
    if value in allowed:
        return True
    if tolerance <= 0:
        return False
    for candidate in allowed:
        if (candidate < 0) != (value < 0) and candidate != 0 and value != 0:
            continue
        if abs(candidate - value) <= tolerance:
            return True
    return False


def _token_matches_bucket(token: _ParsedToken, bucket: _TypedNumbers) -> bool:
    if token.kind == "percent":
        return _matches_allowed(token.val, token.tolerance, bucket.percent)
    if token.kind == "currency":
        if not _matches_allowed(token.val, token.tolerance, bucket.currency_eligible):
            return False
        if bucket.by_currency:
            cur_vals = bucket.by_currency.get(token.currency or "", set())
            return (
                _matches_allowed(token.val, token.tolerance, cur_vals)
                or _matches_allowed(token.val, token.tolerance, bucket.untyped_currency_eligible)
            )
        return True
    return _matches_allowed(token.val, token.tolerance, bucket.plain)


def _parse_numeric_tokens(segment: str) -> list[_ParsedToken] | None:
    """Parse every numeric token in segment; return None if any unparseable magnitude/suffix appears."""
    tokens: list[_ParsedToken] = []
    for match in _NUMBER_TOKEN_RE.finditer(segment):
        sign = match.group("sign") or ""
        num = match.group("num")
        exp = match.group("exp") or ""
        trailing = match.group("trailing") or ""
        trailing_lower = trailing.lower()

        # Reject unrecognized alphanumeric suffixes attached to numbers (e.g. "40e9foo", "40w", "40bn", "0x10").
        if trailing and trailing_lower not in _ALLOWED_TRAILING_LETTERS:
            return None

        raw_val = _to_decimal(f"{sign}{num}{exp}")
        if raw_val is None:
            return None

        frac_places = len(num.split(".", 1)[1]) if "." in num else 0
        exp_val = int(exp[1:]) if exp else 0

        after = segment[match.end() :]
        prefix_text = segment[max(0, match.start() - 6) : match.start()]
        prefix_cur_match = _PREFIX_CURRENCY_RE.search(prefix_text)
        prefix_currency = _normalize_currency(prefix_cur_match.group(1)) if prefix_cur_match else None

        mult = Decimal(1)
        mult_exp = 0
        unit_lower = ""
        if trailing_lower in {"k", "m", "b", "g", "t"}:
            mult, mult_exp = _MAGNITUDE_MULTIPLIERS[trailing_lower]
            if _UNSUPPORTED_SCALE_AFTER_RE.match(after):
                return None
        elif trailing_lower in {"cny", "usd", "hkd", "eur", "gbp", "bp", "bps"}:
            unit_lower = trailing_lower
        else:
            if _UNSUPPORTED_SCALE_AFTER_RE.match(after):
                return None
            unit_match = _UNIT_AFTER_RE.match(after)
            if unit_match:
                mult_token = unit_match.group("mult") or ""
                if mult_token in _MAGNITUDE_MULTIPLIERS:
                    mult, mult_exp = _MAGNITUDE_MULTIPLIERS[mult_token]
                unit_lower = (unit_match.group("unit") or "").lower()
                rest_after = after[unit_match.end() :]
                if mult_token and _UNSUPPORTED_SCALE_AFTER_RE.match(rest_after):
                    return None

        val = raw_val * mult
        if frac_places > 0:
            effective_scale = exp_val + mult_exp - frac_places
            tolerance = (Decimal("0.5") * (Decimal(10) ** effective_scale)) + Decimal("1e-12")
        else:
            tolerance = Decimal(0)

        is_percent = unit_lower in {"%", "％", "百分点"} or prefix_text.strip().endswith("百分之")
        if is_percent:
            tokens.append(_ParsedToken(match.start(), match.end(), val, tolerance, "percent"))
        elif unit_lower == "‰":
            tokens.append(_ParsedToken(match.start(), match.end(), val / Decimal(10), tolerance / Decimal(10), "percent"))
        elif unit_lower in {"bp", "bps"}:
            tokens.append(_ParsedToken(match.start(), match.end(), val / Decimal(100), tolerance / Decimal(100), "percent"))
        else:
            currency = _normalize_currency(unit_lower) or prefix_currency
            if currency is not None:
                tokens.append(_ParsedToken(match.start(), match.end(), val, tolerance, "currency", currency))
            else:
                tokens.append(_ParsedToken(match.start(), match.end(), val, tolerance, "plain"))
    return tokens


_DESCRIPTIVE_EXTREMA_ALIASES = frozenset({"最高", "最低", "最大", "最小"})


def _metric_candidates(
    text: str, aliases: list[str], bank: _FactBank,
) -> set[str] | None:
    # “未退款” describes the included records.
    mentions = _find_entity_mentions(_NON_REFUND_FILTER_RE.sub(" ", text), aliases)
    # Treat descriptive superlatives (最高/最低/最大/最小) as ordinary prose unless the table actually exposes a min/max field.
    mentions = [
        item for item in mentions
        if item[2] not in _DESCRIPTIVE_EXTREMA_ALIASES or bool(bank.field_aliases.get(item[2]))
    ]
    if not mentions:
        return None
    return set.intersection(*(bank.field_aliases.get(alias, set()) for _, _, alias in mentions))


def _matches_claim(
    token: _ParsedToken, entity: str | None, fields: set[str] | None, counted: bool, bank: _FactBank,
) -> bool:
    scope = bank.global_fields if entity is None else {
        name: bucket for (key, name), bucket in bank.entity_fields.items() if key == entity
    }
    if fields is None and not scope:
        bucket = bank.all_facts if entity is None else bank.entities[entity]
        return _token_matches_bucket(token, bucket)

    # Resolve the field by the claim's wording and unit before looking at the value.
    # Otherwise a swapped value could pick its original field out of an ambiguous set.
    eligible = []
    for name, bucket in scope.items():
        if fields is not None and name not in fields:
            continue
        if counted:
            compatible = token.kind == "plain" and bool(bucket.counts)
        elif token.kind == "currency":
            compatible = bool(bucket.by_currency.get(token.currency or "") or bucket.untyped_currency_eligible)
        elif token.kind == "percent":
            compatible = bool(bucket.percent)
        else:
            compatible = bool(bucket.plain)
        if compatible:
            eligible.append(bucket)
    if len(eligible) != 1:
        return False
    if counted:
        return _matches_allowed(token.val, token.tolerance, eligible[0].counts)
    return _token_matches_bucket(token, eligible[0])


def verify_grounded_numbers(narration_text: str, verified_context: dict[str, Any]) -> bool:
    """Return True iff every numeric figure in narration_text is strictly grounded in verified facts."""
    bank = _build_fact_bank(verified_context)

    if _MALFORMED_EXP_RE.search(narration_text):
        return False

    # Mask ONLY exact verified citations and verified identifiers that appeared in published facts.
    working = narration_text
    if bank.citations:
        working = _CITATION_RE.sub(
            lambda m: " " if m.group(0) in bank.citations else m.group(0),
            working,
        )
    if bank.identifiers:
        working = _IDENT_TOKEN_RE.sub(
            lambda m: " " if m.group(0).lower() in bank.identifiers else m.group(0),
            working,
        )

    # Validate ISO dates (YYYY-MM-DD / YYYY/MM/DD) cleanly without misparsing negative numbers.
    date_ok = True

    def _check_date(match: re.Match[str]) -> str:
        nonlocal date_ok
        for grp in match.groups():
            part = _to_decimal(grp)
            if part is None or not _matches_allowed(part, Decimal(0), bank.all_facts.plain):
                date_ok = False
        return " "

    working = _ISO_DATE_RE.sub(_check_date, working)
    if not date_ok:
        return False

    sorted_entity_keys = sorted(bank.entities.keys(), key=len, reverse=True)
    aliases = sorted(_KNOWN_FIELD_ALIASES | bank.field_aliases.keys(), key=len, reverse=True)

    for sentence in _SENTENCE_SPLIT_RE.split(working):
        tokens = _parse_numeric_tokens(sentence)
        if tokens is None:
            return False
        if not tokens:
            continue

        mentions = _find_entity_mentions(sentence, sorted_entity_keys)
        metric_text = list(sentence)
        for start, end, _ in mentions:
            metric_text[start:end] = " " * (end - start)
        metric_text = "".join(metric_text)

        claims = []
        prev_end = 0
        for i, token in enumerate(tokens):
            if not _token_matches_bucket(token, bank.all_facts):
                return False
            next_start = tokens[i + 1].start if i + 1 < len(tokens) else len(sentence)
            prefix = metric_text[prev_end:token.start]
            suffix = metric_text[token.end:next_start]
            fields = _metric_candidates(prefix, aliases, bank)
            explicit_entity = any(prev_end <= start < token.start for start, _, _ in mentions)
            prev_end = token.end
            unit_end = _UNIT_AFTER_RE.match(suffix).end()
            parenthetical = _PARENTHETICAL_METRIC_RE.match(suffix, unit_end)
            trailing_fields = None
            if parenthetical:
                trailing_fields = _metric_candidates(parenthetical[1], aliases, bank)
                if trailing_fields is not None:
                    prev_end += parenthetical.end()
            if (
                fields is None and trailing_fields is None
                and _METADATA_SUFFIX_RE.match(suffix)
                and _token_matches_bucket(token, bank.global_meta)
            ):
                continue
            claims.append((token, prefix, fields, trailing_fields, bool(_COUNT_SUFFIX_RE.match(suffix)), explicit_entity))

        if not claims:
            continue

        first_token, first_prefix, *_ = claims[0]
        parallel_prefix, separator, _ = first_prefix.partition("分别")
        leading_entities = [key for _, end, key in mentions if end <= first_token.start]
        parallel_entities = len(leading_entities) > 1 and len(leading_entities) == len(mentions)
        if parallel_entities and (not separator or len(leading_entities) != len(claims)):
            return False

        parallel_fields = []
        if separator:
            parallel_field_entities = []
            part_start = first_token.start - len(first_prefix)
            for part in _METRIC_LIST_SPLIT_RE.split(parallel_prefix):
                part_end = part_start + len(part)
                fields = _metric_candidates(part, aliases, bank)
                if fields is not None:
                    parallel_fields.append(fields)
                    parallel_field_entities.append([key for start, _, key in mentions if part_start <= start < part_end])
                delimiter = _METRIC_LIST_SPLIT_RE.match(metric_text, part_end)
                part_start = delimiter.end() if delimiter else part_end
            if len(parallel_fields) > 1:
                if len(parallel_fields) != len(claims):
                    return False
                if parallel_entities and parallel_field_entities != [[key] for key in leading_entities]:
                    return False

        for i, (token, _, fields, trailing_fields, counted, explicit_entity) in enumerate(claims):
            entity = None
            if parallel_entities:
                entity = leading_entities[i]
            elif mentions:
                preceding = [key for _, end, key in mentions if end <= token.start]
                entity = preceding[-1] if preceding else mentions[0][2]

            if len(parallel_fields) > 1:
                fields = parallel_fields[i] if i == 0 or fields is None else fields & parallel_fields[i]
            elif parallel_fields and fields is None:
                fields = parallel_fields[0]
            if trailing_fields is not None:
                fields = trailing_fields if fields is None else fields & trailing_fields

            if not parallel_entities and not explicit_entity and fields and fields <= bank.scalar_fields:
                entity = None
            if not _matches_claim(token, entity, fields, counted, bank):
                return False

    return True


def _verified_read(path: Path, expected_sha256: str) -> bytes | None:
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        return None
    return raw


def _build_table_preview(parsed: dict[str, Any], *, is_chart: bool, limit: int) -> dict[str, Any]:
    if not is_chart:
        return {
            "total_rows": parsed.get("total_rows"),
            "key_columns": parsed.get("key_columns"),
            "columns": parsed.get("columns"),
            "units": parsed.get("units"),
            "rows_preview": (parsed.get("rows") or [])[:limit],
        }
    return {
        "x": parsed.get("x"),
        "y": parsed.get("y"),
        "unit": parsed.get("unit"),
        "points_preview": (parsed.get("points") or [])[:limit],
    }


class PostPublicationNarrator:
    """Generate an optional, budgeted, strictly grounded executive summary after publication."""

    def __init__(self, client: OpenAICompatibleClient, settings: LlmSettings) -> None:
        self.client = client
        self.settings = settings

    def narrate(
        self,
        *,
        run_id: str,
        route: Literal["dsl", "python"] | None = None,
        question: str,
        answer: CompletedAnswer,
        bundle: VerifiedBundle,
        store: RunStore,
        budget_config: BudgetConfig | None = None,
        deadline_monotonic: float | None = None,
        cancel: Event | None = None,
        column_labels: Mapping[str, str] | None = None,
    ) -> NarrationResult | None:
        if not self.settings.enabled or not self.settings.narrate:
            return None
        if cancel is not None and cancel.is_set():
            return None

        manifest_raw = _verified_read(bundle.published_dir / "manifest.json", bundle.published.result_sha256)
        if manifest_raw is None:
            return None
        manifest = ResultManifest.model_validate_json(manifest_raw)

        parsed_table: dict[str, Any] | None = None
        is_chart_table = False
        if manifest.tables:
            record = manifest.tables[0]
            for name in ("table.json", "plot-data.json"):
                raw = _verified_read(bundle.published_dir / name, record.sha256)
                if raw is None:
                    continue
                parsed_table = json.loads(raw.decode("utf-8"))
                is_chart_table = name == "plot-data.json"
                break

        base_facts: dict[str, Any] = {
            "verification_level": manifest.verification_level,
            "verified_blocks": [_humanize_column_ids(block.text, column_labels) for block in answer.blocks],
            "metrics": [
                {
                    "metric_id": m.metric_id,
                    "canonical_value": m.canonical_value,
                    "unit": m.unit,
                    "currency": m.currency,
                    "row_count": m.row_count,
                    "period": m.period,
                }
                for m in manifest.metrics
            ],
            "basis_card": _humanize_basis_card(manifest.basis_card.model_dump(mode="json"), column_labels),
        }
        if column_labels:
            base_facts["column_labels"] = dict(column_labels)

        effective_budget = budget_config if budget_config is not None else build_budget_config(self.settings)
        guard = BudgetGuard(store, run_id=run_id, config=effective_budget)
        max_tokens = min(480, self.settings.max_output_tokens, effective_budget.max_call_output_tokens)
        metadata = ModelCallMetadata(
            provider=self.settings.provider_name,
            model_alias=self.settings.model,
            prompt_version="llm_narrate_v1",
            schema_version="rfc_0_2",
            max_output_tokens=max_tokens,
            usage_source="estimated",
        )

        # Build verified facts and prompt messages, shrinking preview rows if needed to fit input cap.
        verified_facts: dict[str, Any] = dict(base_facts)
        messages: list[dict[str, str]] = []
        estimate = 0
        for row_limit in (20, 10, 5, 0):
            candidate_facts = dict(base_facts)
            if parsed_table is not None:
                candidate_facts["table_preview"] = _build_table_preview(
                    parsed_table, is_chart=is_chart_table, limit=row_limit,
                )
            prompt_payload = {**candidate_facts, "question": question}
            candidate_messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(prompt_payload, ensure_ascii=False, separators=(",", ":"))},
            ]
            candidate_estimate = estimate_tokens_upper_bound(
                json.dumps(candidate_messages, ensure_ascii=False, separators=(",", ":"))
            )
            verified_facts = candidate_facts
            messages = candidate_messages
            estimate = candidate_estimate
            if estimate <= effective_budget.max_call_input_tokens:
                break

        effective_deadline = (
            deadline_monotonic
            if deadline_monotonic is not None
            else monotonic() + min(self.settings.timeout_sec, effective_budget.model_http_timeout_sec)
        )

        payload: dict[str, Any] | None = None
        resp_content = ""
        for attempt in range(1, 4):
            if (cancel is not None and cancel.is_set()) or monotonic() >= effective_deadline:
                return None
            try:
                reservation = guard.reserve_call(
                    stage="NARRATE",
                    route=route,
                    metadata=metadata,
                    estimated_input_tokens=estimate,
                    attempt=attempt,
                    is_transport_retry=False,
                )
            except BudgetExhaustedError:
                _LOG.info("Post-publication narration skipped due to budget limit")
                return None

            call_status: Literal["succeeded", "failed", "uncertain"] | None = "succeeded"
            undelivered = False
            compat_retry = False
            call_metadata: ModelCallMetadata | None = None
            try:
                if (cancel is not None and cancel.is_set()) or monotonic() >= effective_deadline:
                    call_status = None
                    guard.cancel_reservation(reservation)
                    return None
                with bind_call_deadline(effective_deadline):
                    parsed_payload, resp = self.client.chat_json(
                        messages,
                        model=self.settings.model,
                        max_tokens=max_tokens,
                        temperature=0.0,
                        deadline_monotonic=effective_deadline,
                    )
                if resp.usage.is_observed:
                    call_metadata = ModelCallMetadata(
                        provider=metadata.provider,
                        model_alias=metadata.model_alias,
                        prompt_version=metadata.prompt_version,
                        schema_version=metadata.schema_version,
                        max_output_tokens=metadata.max_output_tokens,
                        input_tokens=resp.usage.prompt_tokens,
                        output_tokens=resp.usage.completion_tokens,
                        usage_source="provider",
                        cached_input_tokens=max(0, resp.usage.prompt_cache_hit_tokens or 0),
                    )
                payload = parsed_payload
                resp_content = resp.content
            except BudgetExhaustedError:
                call_status = None
                guard.cancel_reservation(reservation)
                return None
            except TransportRetryableError:
                call_status = "failed"
                undelivered = True
                return None
            except CompatRetryableError:
                call_status = "failed"
                if attempt >= 3:
                    return None
                compat_retry = True
            except (DeliveryUncertainError, TimeoutError):
                call_status = "uncertain"
                return None
            except (LlmClientError, RuntimeError):
                call_status = "failed"
                _LOG.warning("Post-publication narration skipped due to model call error")
                return None
            finally:
                if call_status is not None:
                    usage = guard.finalize_call(
                        reservation,
                        metadata=call_metadata,
                        status=call_status,
                        undelivered=undelivered,
                    )
                    if call_status != "uncertain":
                        try:
                            guard.check_after_request(usage)
                        except BudgetExhaustedError:
                            payload = None
            if not compat_retry:
                break

        if not isinstance(payload, dict):
            return None
        if contains_secret(resp_content, self.settings.api_key) or contains_secret(
            json.dumps(payload, ensure_ascii=False), self.settings.api_key,
        ):
            _LOG.warning("Post-publication narration rejected: credential echo detected")
            return None

        summary = payload.get("summary")
        if not isinstance(summary, str):
            return None
        summary = summary.strip()
        if not summary or len(summary) > 1200:
            return None
        if contains_secret(summary, self.settings.api_key):
            _LOG.warning("Post-publication narration rejected: credential echo detected")
            return None
        if not verify_grounded_numbers(summary, verified_facts):
            _LOG.warning("Post-publication narration rejected: ungrounded numeric figure detected")
            return None

        # Always record the registered configured model alias, never untrusted provider response fields.
        return NarrationResult(
            text=summary,
            model=self.settings.model,
            grounded=True,
            created_at_utc=datetime.now(UTC).isoformat(),
        )
