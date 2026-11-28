"""Offline templates for the six public L1 questions."""

from unicodedata import normalize

from agent_app.dsl.validator import PlanValidationError
from agent_app.schemas import (
    AggregateItem, ChartSpec, Filter, Options, OutputSpec, PlanIn, PlanOut, ResultField, SortKey, Step,
)

_QUESTIONS = {
    "L1-01": "2025 年第一季度，华东地区未退款的订单明细有多少行？按 CSV 明细逐行统计，保留重复订单号。",
    "L1-02": "按品类统计 2025 年第四季度未退款明细的行数和金额合计（元）。按原始行计，跳过品类或金额为空的行。",
    "L1-03": "画一张 2025 年各品类退款明细行数的柱状图，横轴是品类，纵轴是行数。逐行计数，不考虑金额和重复订单号。品类为空的行跳过。按行数从高到低排列，同数时按品类字典序排列。",
    "L1-04": "列出 2025-12-31 三个资产各自的净值，按资产 ID 升序返回。只读这一天的观测。",
    "L1-05": "2025 年第四季度，按行业汇总公司数和当季营收合计，金额单位为元。",
    "L1-06": "2025 年 11 月未退款明细中，有金额的记录是多少行？这些行的平均金额是多少元？按原始明细行算，金额空值不进分母。",
}

_REQUIRED_COLUMNS = {
    "L1-01": {"c03": "order_date", "c05": "region", "c07": "is_refunded"},
    "L1-02": {"c03": "order_date", "c04": "category", "c06": "amount_cny", "c07": "is_refunded"},
    "L1-03": {"c03": "order_date", "c04": "category", "c07": "is_refunded"},
    "L1-04": {"c01": "date", "c02": "asset_id", "c04": "nav"},
    "L1-05": {"c01": "company_id", "c02": "quarter", "c05": "sector", "c07": "revenue_cny"},
    "L1-06": {"c03": "order_date", "c06": "amount_cny", "c07": "is_refunded"},
}


def _normalize_question(question: str) -> str:
    return "".join(normalize("NFKC", question).casefold().split())


_TASK_BY_QUESTION = {_normalize_question(question): task_id for task_id, question in _QUESTIONS.items()}


def _dataset_for_task(task_id: str, plan_in: PlanIn) -> str:
    required = _REQUIRED_COLUMNS[task_id]
    candidates = []
    for dataset in plan_in.ctx.datasets:
        labels = {column.id: column.label for column in plan_in.available_columns if column.dataset_id == dataset.id}
        if all(labels.get(column_id) == label for column_id, label in required.items()):
            candidates.append(dataset.id)
    if len(candidates) != 1:
        raise PlanValidationError("COLUMN_MISMATCH", "The fixture requires one dataset with its declared column layout")
    return candidates[0]


def _order_dates(start: str, end: str) -> list[Filter]:
    return [Filter(column_id="c03", operator="gte", value=start), Filter(column_id="c03", operator="lte", value=end)]


def _refund(status: int) -> Filter:
    return Filter(column_id="c07", operator="eq", value=status)


def _not_null(column_id: str) -> Filter:
    return Filter(column_id=column_id, operator="is_not_null", value=None)


def _count(output: str = "row_count") -> AggregateItem:
    return AggregateItem(output=output, reducer="count", column=None, count_mode="rows", filters=[], quantile=None)


def _aggregate(output, reducer, column) -> AggregateItem:
    return AggregateItem(output=output, reducer=reducer, column=column, count_mode=None, filters=[], quantile=None)


def _field(name, kind, unit=None, *, source=None, nullable=False) -> ResultField:
    return ResultField(field=name, source_field=source or name, type=kind, unit=unit, nullable=nullable)


def _make_plan(
    dataset_id: str,
    filters: list[Filter],
    fields: list[ResultField],
    *,
    aggregations: list[AggregateItem] | None = None,
    group_by: list[str] | None = None,
    order_by: list[SortKey] | None = None,
    key_columns: list[str] | None = None,
    chart: ChartSpec | None = None,
) -> PlanOut:
    steps = [Step(id="s1", op="filter", inputs=[dataset_id], columns=[], options=Options(filters=filters))]
    if aggregations is None:
        steps.append(Step(id="s2", op="select", inputs=["s1"], columns=[field.source_field for field in fields], options=Options()))
    else:
        steps.append(Step(id="s2", op="aggregate", inputs=["s1"], columns=[],
                          options=Options(group_by=group_by or [], aggregations=aggregations)))

    output_order = []
    if order_by:
        steps.append(Step(id="s3", op="sort", inputs=["s2"], columns=[], options=Options(order_by=order_by)))
        field_by_source = {field.source_field: field.field for field in fields}
        output_order = [SortKey(column_id=field_by_source[key.column_id], direction=key.direction) for key in order_by]
    kind = "chart" if chart else "table" if key_columns else "scalar"
    return PlanOut(
        route="dsl", steps=steps, boundary=None,
        result=OutputSpec(kind=kind, source=steps[-1].id, fields=fields, key_columns=key_columns or [],
                          order_by=output_order, chart=chart),
    )


def _l1_plan(task_id: str, dataset_id: str) -> PlanOut:
    row_count = _field("row_count", "integer", "count")
    if task_id == "L1-01":
        filters = [*_order_dates("2025-01-01", "2025-03-31"),
                   Filter(column_id="c05", operator="eq", value="华东"), _refund(0)]
        return _make_plan(dataset_id, filters, [row_count], aggregations=[_count()])
    if task_id == "L1-02":
        return _make_plan(
            dataset_id,
            [*_order_dates("2025-10-01", "2025-12-31"), _refund(0), _not_null("c04"), _not_null("c06")],
            [_field("category", "string", source="c04"), row_count, _field("total_amount_cny", "decimal", "CNY")],
            aggregations=[_count(), _aggregate("total_amount_cny", "sum", "c06")],
            group_by=["c04"], order_by=[SortKey(column_id="c04", direction="asc")], key_columns=["category"],
        )
    if task_id == "L1-03":
        return _make_plan(
            dataset_id,
            [*_order_dates("2025-01-01", "2025-12-31"), _refund(1), _not_null("c04")],
            [_field("category", "string", source="c04"), _field("refunded_rows", "integer", "count")],
            aggregations=[_count("refunded_rows")], group_by=["c04"],
            order_by=[SortKey(column_id="refunded_rows", direction="desc"), SortKey(column_id="c04", direction="asc")],
            key_columns=["category"], chart=ChartSpec(kind="bar", step_id="s3", x="c04", y="refunded_rows"),
        )
    if task_id == "L1-04":
        return _make_plan(
            dataset_id, [Filter(column_id="c01", operator="eq", value="2025-12-31")],
            [_field("asset_id", "string", source="c02"), _field("nav", "decimal", "NAV", source="c04")],
            order_by=[SortKey(column_id="c02", direction="asc")], key_columns=["asset_id"],
        )
    if task_id == "L1-05":
        return _make_plan(
            dataset_id, [Filter(column_id="c02", operator="eq", value="2025Q4")],
            [_field("sector", "string", source="c05"), _field("company_count", "integer", "count"),
             _field("revenue_cny", "decimal", "CNY")],
            aggregations=[_aggregate("company_count", "count_distinct", "c01"), _aggregate("revenue_cny", "sum", "c07")],
            group_by=["c05"], order_by=[SortKey(column_id="c05", direction="asc")], key_columns=["sector"],
        )
    return _make_plan(
        dataset_id,
        [*_order_dates("2025-11-01", "2025-11-30"), _refund(0), _not_null("c06")],
        [row_count, _field("average_amount_cny", "number", "CNY", nullable=True)],
        aggregations=[_count(), _aggregate("average_amount_cny", "mean", "c06")],
    )


class L1FixturePlanner:
    def __init__(
        self,
        *,
        task_id: str | None = None,
        fault_task_ids: set[str] | None = None,
        always_invalid_task_ids: set[str] | None = None,
    ) -> None:
        self._task_id = task_id
        self._fault_task_ids = frozenset(fault_task_ids or ())
        self._always_invalid_task_ids = frozenset(always_invalid_task_ids or ())

    def propose_plan(
        self,
        plan_in: PlanIn,
        *,
        retry_feedback: str | None = None,
        retry_index: int = 0,
        task_id: str | None = None,
    ) -> PlanOut:
        question = _normalize_question(plan_in.question)
        task_id = task_id or self._task_id or _TASK_BY_QUESTION.get(question) or question.upper()
        if task_id not in _QUESTIONS:
            raise PlanValidationError("POLICY_DENIED", "No M1 fixture matches the question")
        plan = _l1_plan(task_id, _dataset_for_task(task_id, plan_in))
        recover = retry_index >= 1 and bool(retry_feedback)
        if task_id in self._always_invalid_task_ids or (task_id in self._fault_task_ids and not recover):
            plan.steps[0].options.filters[0].column_id = "c99"
        return plan
