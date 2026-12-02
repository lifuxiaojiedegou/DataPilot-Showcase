"""Public demo scenarios and deterministic interactive planning."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agent_app.dsl.validator import PlanValidationError
from agent_app.interactive.schemas import ClarificationOption, DynamicTurnContext
from agent_app.planner.fixtures import (
    M3FixturePlanner, _L2_QUESTIONS, _L3_QUESTIONS, _L4_QUESTIONS, _QUESTIONS,
    _aggregate, _count, _dataset_for_layout, _field, _finish_plan, _normalize_question, _refund,
)
from agent_app.runtime_core.tabular import CSV_PARSER_PROFILES
from agent_app.schemas import (
    BasisCard, BoundaryPair, Calendar, Candidate, Cleaning, CodegenIn, Deduplication,
    FillRule, Filter, HealIn, MetricCall, Options, OutputSpec, PlanDecision, PlanIn,
    PlanOut, PythonIntent, SortKey, Step, TerminalDecision,
)


DEMO_DATA_ROOT = Path(__file__).resolve().parents[3] / "benchmark" / "data"


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    category: str
    description: str
    dataset_files: tuple[str, ...]
    question: str
    route_hint: Literal["dsl", "decision", "python"] = "dsl"
    requires_python_approval: bool = False
    is_clarification_demo: bool = False


_ORDERS = ("retail_orders.csv",)
_NAV = ("nav_daily.csv",)
_FINANCIALS = ("corp_financials.csv",)
_PYTHON_QUESTION = "计算订单金额相对其中位数的绝对偏差中位数（元），跳过金额为空的明细。"

SCENARIOS = (
    Scenario("orders_category_summary", "业务汇总 · Q4 各品类未退款金额", "业务表",
             "按品类汇总订单行数和金额，可查看单行证据。", _ORDERS, _QUESTIONS["L1-02"]),
    Scenario("orders_refund_chart", "退款明细 · 品类柱状图", "业务表",
             "按品类统计 2025 年退款明细行数，并绘制柱状图。", _ORDERS, _QUESTIONS["L1-03"]),
    Scenario("orders_dedup_region", "数据清洗 · 去重后的分地区订单", "业务表",
             "先保留每个订单号最早写入的明细，再按地区汇总。", _ORDERS, _L2_QUESTIONS["L2-03"]),
    Scenario("nav_financial_asof", "时点对齐 · 净值与已披露财报", "金融表",
             "用披露日期把净值观测和当时可获得的财报对齐。", _NAV + _FINANCIALS, _L2_QUESTIONS["L2-06"]),
    Scenario("nav_return_drawdown", "收益风险 · 净值区间计算", "金融表",
             "以累计收益为起点，同一数据也可运行最大回撤夹具。", _NAV, _L3_QUESTIONS["L3-01"]),
    Scenario("corp_roe", "财务指标 · 单季度 ROE", "金融表",
             "用期初和期末的平均权益计算指定公司的季度 ROE。", _FINANCIALS, _L3_QUESTIONS["L3-04"]),
    Scenario("nav_benchmark_corr", "相关性 · 资产与基准", "金融表",
             "按日期配对资产和基准的日收益，计算 Pearson 相关系数。", _NAV, _L3_QUESTIONS["L3-06"]),
    Scenario("clarify_best_asset", "澄清追问 · 哪只资产最好", "交互",
             "选定累计收益或最大回撤后，按该指标计算排名。", _NAV, _L4_QUESTIONS["L4-05"],
             route_hint="decision", is_clarification_demo=True),
    Scenario("python_audited_demo", "授权 Python · 订单金额离散程度", "业务表",
             "授权本次 Python 沙箱运行，计算订单金额的绝对偏差中位数。", _ORDERS, _PYTHON_QUESTION,
             route_hint="python", requires_python_approval=True),
)
SCENARIOS_BY_ID = {scenario.id: scenario for scenario in SCENARIOS}

_BEST_ASSET = _normalize_question(_L4_QUESTIONS["L4-05"])
_PYTHON_DEMO = _normalize_question(_PYTHON_QUESTION)
_BEST_ASSET_OPTIONS = (
    ClarificationOption(id="cumulative_return", label="按累计收益最高排名", impact="采用样本区间累计收益比较各资产表现"),
    ClarificationOption(id="max_drawdown", label="按最大回撤最小排名", impact="采用样本区间最大回撤衡量下行风险"),
)
_NAV_LAYOUT = {"c01": "date", "c02": "asset_id", "c04": "nav"}
_ORDERS_LAYOUT = {"c03": "order_date", "c04": "category", "c05": "region", "c06": "amount_cny", "c07": "is_refunded"}
_PYTHON_STATISTIC = "median_absolute_deviation"


def _rank_best_asset(dataset_id: str, metric: Literal["cumulative_return", "max_drawdown"]) -> PlanOut:
    calendar = Calendar(source_step=dataset_id, date_column="c01")
    cleaning = Cleaning(clean_rule="calendar_neighbor_spike", action="mark", calendar=calendar,
                        date_column="c01", group_by=["c02"], multiplier=1.30)
    auxiliary = [] if metric == "cumulative_return" else ["peak_date", "trough_date"]
    steps = [
        Step(id="s1", op="clean", inputs=[dataset_id], columns=["c04"], options=Options(cleaning=cleaning)),
        Step(id="s2", op="filter", inputs=["s1"], columns=[], options=Options(filters=[
            Filter(column_id="is_spike", operator="eq", value=False),
        ])),
        Step(id="s3", op="metric", inputs=["s2"], columns=[], options=Options(
            calendar=calendar, date_column="c01", group_by=["c02", "is_spike"],
            metrics=[MetricCall(output=metric, name=metric, fields=["c04"], auxiliary_outputs=auxiliary)],
        )),
        # Only the non-spike group remains. Keep its best score and break ties by asset ID.
        Step(id="s4", op="deduplicate", inputs=["s3"], columns=[], options=Options(deduplicate=Deduplication(
            keys=["is_spike"], keep="first", order_by=[
                SortKey(column_id=metric, direction="desc" if metric == "cumulative_return" else "asc"),
                SortKey(column_id="c02", direction="asc"),
            ],
        ))),
    ]
    return _finish_plan(
        steps, [_field("asset_id", "string", source="c02"), _field(metric, "number", "ratio", nullable=True),
                *[_field(name, "string", nullable=True) for name in auxiliary]],
        key_columns=["asset_id"],
    )


def _order_followup(plan_in: PlanIn, question: str, context: DynamicTurnContext) -> PlanOut | None:
    basis = context.last_basis_card
    source = next((item for item in context.published_artifacts if item.run_id == context.last_basis_run_id), None)
    if basis is None or source is None or source.key_columns not in (["category"], ["region"]):
        return None
    confirmations = context.confirmed_clarifications
    refund_policy = confirmations.get("refund_policy")
    if any(token in question for token in ("包含退款", "包括退款", "不剔除退款", "不排除退款", "includerefunds")):
        refund_policy = "include_refunds"
    elif any(token in question for token in ("排除退款", "剔除退款", "未退款", "不含退款", "excluderefunds")):
        refund_policy = "exclude_refunds"
    elif any(token in question for token in ("只看退款", "仅退款", "refundsonly")):
        refund_policy = "refunds_only"
    metric = confirmations.get("order_metric")
    if any(token in question for token in ("平均金额", "均价", "averageamount")):
        metric = "average_amount"
    elif any(token in question for token in ("金额中位数", "medianamount")):
        metric = "median_amount"
    elif any(token in question for token in ("合计金额", "金额合计", "总金额", "totalamount")):
        metric = "total_amount"
    refund_value = {"include_refunds": None, "exclude_refunds": 0, "refunds_only": 1}
    metrics = {"average_amount": "mean", "median_amount": "median", "total_amount": "sum"}
    if refund_policy not in refund_value and metric not in metrics:
        return None

    dataset_id = _dataset_for_layout(_ORDERS_LAYOUT, plan_in)
    group_name, = source.key_columns
    group_column = "c04" if group_name == "category" else "c05"
    filters = list(basis.filters)
    if refund_policy in refund_value:
        filters = [item for item in filters if item.column_id != "c07"]
        if refund_value[refund_policy] is not None:
            filters.append(_refund(refund_value[refund_policy]))
    steps = []
    if basis.deduplication is not None:
        steps.append(Step(id="dedup", op="deduplicate", inputs=[dataset_id], columns=[],
                          options=Options(deduplicate=basis.deduplication)))
    steps.append(Step(id="filtered", op="filter", inputs=[steps[-1].id if steps else dataset_id],
                      columns=[], options=Options(filters=filters)))
    if group_name == "region":
        steps.append(Step(id="filled", op="fillna", inputs=[steps[-1].id], columns=[],
                          options=Options(fill=[FillRule(column_id=group_column, value="未知")])))
    reducer = metrics.get(metric, "sum")
    amount = f"{metric}_cny" if metric in metrics else "total_amount_cny"
    count = "row_count" if group_name == "category" else "order_count"
    steps.append(Step(id="grouped", op="aggregate", inputs=[steps[-1].id], columns=[], options=Options(
        group_by=[group_column], aggregations=[_count(count), _aggregate(amount, reducer, "c06")],
    )))
    return _finish_plan(
        steps, [_field(group_name, "string", source=group_column), _field(count, "integer", "count"),
                _field(amount, "number" if reducer == "mean" else "decimal", "CNY", nullable=True)],
        order_by=[SortKey(column_id=group_column, direction="asc")], key_columns=[group_name],
    )


class InteractiveDemoPlanner(M3FixturePlanner):
    """Use the existing fixtures with context-aware demo turns."""

    def propose_plan(
        self, plan_in: PlanIn, *, retry_feedback: str | None = None, retry_index: int = 0,
        task_id: str | None = None, turn_context: DynamicTurnContext | None = None,
        authorized_python_approvals: frozenset[str] = frozenset(),
    ) -> PlanDecision:
        question = _normalize_question(plan_in.question)
        if question == _BEST_ASSET:
            dataset_id = _dataset_for_layout(_NAV_LAYOUT, plan_in)
            metric = turn_context.confirmed_clarifications.get("metric") if turn_context else None
            if metric in ("cumulative_return", "max_drawdown"):
                return _rank_best_asset(dataset_id, metric)
            return TerminalDecision(route="decision", decision=BoundaryPair(status="clarification", reason_code="ambiguous_metric"),
                                    detail_ids=["metric"])
        if question == _PYTHON_DEMO:
            return self._python_intent(plan_in, authorized_python_approvals)
        if (turn_context is not None and task_id is None and question not in self._task_by_question
                and question.upper() not in self._task_by_question.values()):
            if followup := _order_followup(plan_in, question, turn_context):
                return followup
        return super().propose_plan(plan_in, retry_feedback=retry_feedback, retry_index=retry_index, task_id=task_id)

    @staticmethod
    def clarification_options(question: str, fields: Sequence[str]) -> list[ClarificationOption]:
        if _normalize_question(question) == _BEST_ASSET and tuple(fields) == ("metric",):
            return [option.model_copy() for option in _BEST_ASSET_OPTIONS]
        return []

    @staticmethod
    def _python_intent(plan_in: PlanIn, approvals: frozenset[str]) -> PythonIntent:
        dataset_id = _dataset_for_layout(_ORDERS_LAYOUT, plan_in) if approvals else "orders"
        if approvals:
            dataset = next(dataset for dataset in plan_in.ctx.datasets if dataset.id == dataset_id)
            if dataset.parser_profile_id not in CSV_PARSER_PROFILES:
                raise PlanValidationError("INPUT_INVALID", "This Python demo uses a CSV dataset")
        # Let the graph apply its standard approval check before CODEGEN.
        return PythonIntent(
            route="python", goal=_PYTHON_QUESTION, outside_dsl_reason=_PYTHON_STATISTIC,
            approval_id=min(approvals, default="python_approval_required"),
            result=OutputSpec(kind="scalar", source=dataset_id, fields=[
                _field(_PYTHON_STATISTIC, "decimal", "CNY", source="amount_cny"),
            ], key_columns=[], order_by=[], chart=None),
            basis_card=BasisCard(filters=[Filter(column_id="c06", operator="is_not_null", value=None)],
                                 deduplication=None, alignment=None, denominator=None,
                                 annualization_k=None, warning_codes=[]),
            invariants=["finite_numbers", "non_negative"],
        )


_PYTHON_CODE = """\
import json
from decimal import Decimal
from statistics import median
from runtime_core.tabular import iter_tabular_rows, source_column, source_value

def run(in_dir, out_dir, context):
    dataset = next(dataset for dataset in context['datasets'] if dataset['id'] == {dataset_id!r})
    rows = iter_tabular_rows(
        in_dir / (dataset['id'] + '.csv'),
        parser_profile_id=dataset['parser_profile_id'],
        header_row=dataset.get('header_row', 1),
    )
    amount_column = source_column(next(rows), 'c06')
    amounts = []
    for row in rows:
        value = source_value(row, amount_column)
        if value is not None and value.strip():
            amounts.append(Decimal(value))
    center = median(amounts)
    deviation = median([abs(amount - center) for amount in amounts])
    output = {{'kind': 'scalar', 'status': 'ok', 'fields': {{
        'median_absolute_deviation': {{'value': format(deviation, 'f'), 'unit': 'CNY', 'row_count': len(amounts)}},
    }}}}
    (out_dir / 'result.json').write_text(json.dumps({{'output': output}}), encoding='utf-8')
"""


class InteractiveDemoCodegen:
    model_metadata = staticmethod(M3FixturePlanner.model_metadata)

    @staticmethod
    def generate_code(codegen_in: CodegenIn) -> Candidate:
        intent = codegen_in.plan
        if intent.outside_dsl_reason != _PYTHON_STATISTIC or intent.result.source not in {
            dataset.id for dataset in codegen_in.ctx.datasets
        }:
            raise ValueError("No Python fixture matches the intent")
        return Candidate(python=_PYTHON_CODE.format(dataset_id=intent.result.source))

    @staticmethod
    def heal_code(heal_in: HealIn) -> Candidate:
        raise ValueError("No repair fixture for the deterministic Python demo")
