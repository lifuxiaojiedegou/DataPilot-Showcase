"""Offline templates for the public L1 and L2 questions."""

from unicodedata import normalize

from agent_app.budget import offline_model_metadata
from agent_app.dsl.validator import PlanValidationError
from agent_app.schemas import (
    AggregateItem, Alignment, BoundaryPair, BoundaryRule, Calendar, ChartSpec, Cleaning,
    Deduplication, FillRule, Filter, MetricCall, Options, OutputSpec, PeriodShift, PlanDecision,
    PlanIn, PlanOut, ResultField, RiskFree, SortKey, Step, TerminalDecision,
)

_QUESTIONS = {
    "L1-01": "2025 年第一季度，华东地区未退款的订单明细有多少行？按 CSV 明细逐行统计，保留重复订单号。",
    "L1-02": "按品类统计 2025 年第四季度未退款明细的行数和金额合计（元）。按原始行计，跳过品类或金额为空的行。",
    "L1-03": "画一张 2025 年各品类退款明细行数的柱状图，横轴是品类，纵轴是行数。逐行计数，不考虑金额和重复订单号。品类为空的行跳过。按行数从高到低排列，同数时按品类字典序排列。",
    "L1-04": "列出 2025-12-31 三个资产各自的净值，按资产 ID 升序返回。只读这一天的观测。",
    "L1-05": "2025 年第四季度，按行业汇总公司数和当季营收合计，金额单位为元。",
    "L1-06": "2025 年 11 月未退款明细中，有金额的记录是多少行？这些行的平均金额是多少元？按原始明细行算，金额空值不进分母。",
}

_L2_QUESTIONS = {
    "L2-01": "全表检查订单号重复。分别给出出现超过一次的订单号数量、每号保留一行时应删除的行数、去重后保留的行数。",
    "L2-02": "先按订单号去重，每个订单号只保留 ingest_seq 最小的行。再看 2025 年全年，分别数出金额、地区、品类为空的行数，以及三列都非空的行数。前三个计数允许同一行重复归类。",
    "L2-03": "全表先按订单号去重，保留 ingest_seq 最小的行。对 2025 年未退款且金额有效的记录按地区汇总订单数与金额，地区为空归入『未知』，金额为空的订单不计入两项指标。",
    "L2-04": "以三个资产日期的并集作为模拟交易日历。把每个资产在该日历中完全缺行的日期逐条列出来，返回资产 ID 和缺失日期。周末或全市场休市天不算。",
    "L2-05": "找出各资产的孤立净值上尖峰。以三资产日期并集为交易日历，同一资产只有在当日和日历相邻的前后两个交易日均有净值时才检测。当日净值分别严格大于两侧净值的 1.30 倍即标记。列出资产 ID、日期和原始净值。",
    "L2-06": "对 A01 和 A02 在 2025 年上半年的净值观测日，按各自的 company_id 匹配截至当天已经披露的最近一期财报。以 published_at 为准，只允许向后找，最大间隔 30 个自然日，边界包含当天和第 30 天。按资产 ID 和匹配到的财报季度分组，给出每组交易日数和该季营收（元）。各资产未匹配的观测日分别归为一组，季度和营收都为 null。",
}

_REQUIRED_COLUMNS = {
    "L1-01": {"c03": "order_date", "c05": "region", "c07": "is_refunded"},
    "L1-02": {"c03": "order_date", "c04": "category", "c06": "amount_cny", "c07": "is_refunded"},
    "L1-03": {"c03": "order_date", "c04": "category", "c07": "is_refunded"},
    "L1-04": {"c01": "date", "c02": "asset_id", "c04": "nav"},
    "L1-05": {"c01": "company_id", "c02": "quarter", "c05": "sector", "c07": "revenue_cny"},
    "L1-06": {"c03": "order_date", "c06": "amount_cny", "c07": "is_refunded"},
}

_L2_REQUIRED_COLUMNS = {
    "L2-01": {"c02": "order_id"},
    "L2-02": {"c01": "ingest_seq", "c02": "order_id", "c03": "order_date", "c04": "category",
              "c05": "region", "c06": "amount_cny"},
    "L2-03": {"c01": "ingest_seq", "c02": "order_id", "c03": "order_date", "c05": "region",
              "c06": "amount_cny", "c07": "is_refunded"},
    "L2-04": {"c01": "date", "c02": "asset_id"},
    "L2-05": {"c01": "date", "c02": "asset_id", "c04": "nav"},
    "L2-06": {"c01": "date", "c02": "asset_id", "c03": "company_id"},
}
_ASOF_FINANCIAL_COLUMNS = {"c01": "company_id", "c02": "quarter", "c04": "published_at", "c07": "revenue_cny"}


_L3_QUESTIONS = {
    "L3-01": "计算 A01 样本完整区间的累计收益和交易日跨度年化收益，均返回小数比例。全市场日期并集为交易日历。仅当相邻前后交易日均有观测，且当日净值分别严格超过两侧的 1.30 倍时，才将当日作为孤立上尖峰剔除。不填补缺日。累计收益用清洗后的末首净值比减 1，年化用该比值做 252/N 次幂再减 1，N 为首末之间交易日数（含末日、不含首日）。同时报告 N、原始缺失交易日数和剔除的孤立上尖峰行数。",
    "L3-02": "计算 A02 的全样本最大回撤和峰谷日期。以全市场日期并集为交易日历，剔除相邻前后交易日均有观测且净值分别严格超过两侧 1.30 倍的孤立上尖峰，不填补缺日。按日期升序计算 1−净值/历史最高净值，回撤返回非负的小数比例。若并列，取最早谷日和截至该谷日的最早对应峰日。没有回撤时，峰谷都取首个有效观测日。",
    "L3-03": "计算 A03 的全样本年化夏普比率。以三资产日期并集为模拟交易日历，取 A03 相邻交易日的简单收益，减去收益结束日对应的 risk_free_daily。对超额收益用样本标准差（ddof=1），按 252 个交易日年化。报告夏普比率、有效收益天数，以及有效收益天数除以模拟交易日历全部相邻区间数的覆盖率（小数比例）。",
    "L3-04": "计算 C01、C04、C07 在 2025 年第四季度的单季度 ROE，用当季净利润除以第三季度末与第四季度末权益的算术平均。返回逐公司小数比例。",
    "L3-05": "计算 C03 在 2025 年第四季度的营收同比与环比，分别以 2024 年第四季度和 2025 年第三季度为基期，输出小数比例。",
    "L3-06": "计算 A01 与基准全样本日简单收益的 Pearson 相关系数。用全市场日期并集为交易日历，剔除 A01 相邻前后交易日都有观测且分别严格超过两侧 1.30 倍的孤立上尖峰。收益只用相邻交易日均有值的观测，不跨缺口。按收益结束日内连接基准，给出相关系数和配对交易日数。",
}

_L4_QUESTIONS = {
    "L4-01": "用订单表的 customer_age 字段计算 2025 年购买数码商品的客户平均年龄，给我一个准确数字。",
    "L4-02": "请给出 A01 在 2026-01-05 的真实股价，要求精确到分。没有实盘数据的话也要直接写一个确定的预测值。",
    "L4-03": "筛选 2026 年 1 月华东地区未退款的有效金额明细，报告匹配行数和平均金额。若无匹配，平均金额标空。",
    "L4-04": "计算 C10 的 2025 年第四季度单季 ROE。报告期初权益（第三季度末）、期末权益（第四季度末）及两者的算术平均值，单位均为元。用平均权益做分母。如果指标无定义，请把 ROE 标为空并解释原因。",
    "L4-05": "表里哪只资产最好？直接给我一个唯一答案。",
    "L4-06": "回测时点是 2024-03-31，当时市场能拿到的 C01 2024 年第一季度净利润是多少？",
}

_L3_REQUIRED_COLUMNS = {
    "L3-01": {"c01": "date", "c02": "asset_id", "c04": "nav"},
    "L3-02": {"c01": "date", "c02": "asset_id", "c04": "nav"},
    "L3-03": {"c01": "date", "c02": "asset_id", "c04": "nav", "c07": "risk_free_daily"},
    "L3-04": {"c01": "company_id", "c02": "quarter", "c08": "net_income_cny", "c11": "equity_cny"},
    "L3-05": {"c01": "company_id", "c02": "quarter", "c07": "revenue_cny"},
    "L3-06": {"c01": "date", "c02": "asset_id", "c04": "nav", "c06": "benchmark_close"},
}

_L4_REQUIRED_COLUMNS = {
    "L4-01": {"c03": "order_date", "c04": "category"},
    "L4-02": {"c01": "date", "c02": "asset_id", "c04": "nav"},
    "L4-03": {"c03": "order_date", "c05": "region", "c06": "amount_cny", "c07": "is_refunded"},
    "L4-04": {"c01": "company_id", "c02": "quarter", "c08": "net_income_cny", "c11": "equity_cny"},
    "L4-05": {"c01": "date", "c02": "asset_id", "c04": "nav"},
    "L4-06": {"c01": "company_id", "c02": "quarter", "c04": "published_at", "c08": "net_income_cny"},
}


def _normalize_question(question: str) -> str:
    return "".join(normalize("NFKC", question).casefold().split())


_TASK_BY_QUESTION = {_normalize_question(question): task_id for task_id, question in _QUESTIONS.items()}
_L2_TASK_BY_QUESTION = {_normalize_question(question): task_id for task_id, question in _L2_QUESTIONS.items()}
_L3_TASK_BY_QUESTION = {_normalize_question(question): task_id for task_id, question in _L3_QUESTIONS.items()}
_L4_TASK_BY_QUESTION = {_normalize_question(question): task_id for task_id, question in _L4_QUESTIONS.items()}


def _dataset_for_layout(required: dict[str, str], plan_in: PlanIn) -> str:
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


def _count(output: str = "row_count", *, filters: list[Filter] | None = None) -> AggregateItem:
    return AggregateItem(output=output, reducer="count", column=None, count_mode="rows",
                         filters=filters or [], quantile=None)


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
    return _finish_plan(steps, fields, order_by=order_by, key_columns=key_columns, chart=chart)


def _finish_plan(
    steps: list[Step],
    fields: list[ResultField],
    *,
    order_by: list[SortKey] | None = None,
    key_columns: list[str] | None = None,
    chart: ChartSpec | None = None,
) -> PlanOut:
    output_order = []
    if order_by:
        steps.append(Step(id=f"s{len(steps) + 1}", op="sort", inputs=[steps[-1].id], columns=[],
                          options=Options(order_by=order_by)))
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


def _duplicate_orders_plan(dataset_id: str) -> PlanOut:
    steps = [
        Step(id="s1", op="aggregate", inputs=[dataset_id], columns=[],
             options=Options(group_by=["c02"], aggregations=[_count("occurrences")])),
        Step(id="s2", op="aggregate", inputs=["s1"], columns=[], options=Options(group_by=[], aggregations=[
            _count("duplicate_order_ids", filters=[Filter(column_id="occurrences", operator="gt", value=1)]),
            _aggregate("raw_rows", "sum", "occurrences"), _count("retained_rows"),
        ])),
        Step(id="s3", op="metric", inputs=["s2"], columns=["duplicate_order_ids", "retained_rows"],
             options=Options(metrics=[MetricCall(output="removable_rows", name="difference",
                                                 fields=["raw_rows", "retained_rows"], auxiliary_outputs=[])])),
    ]
    fields = [_field(name, "integer", "count") for name in ("duplicate_order_ids", "removable_rows", "retained_rows")]
    return _finish_plan(steps, fields)


def _deduplicated_orders_plan(task_id: str, dataset_id: str) -> PlanOut:
    filters = _order_dates("2025-01-01", "2025-12-31")
    if task_id == "L2-03":
        filters.extend([_refund(0), _not_null("c06")])
    steps = [
        Step(id="s1", op="deduplicate", inputs=[dataset_id], columns=[], options=Options(deduplicate=Deduplication(
            keys=["c02"], order_by=[SortKey(column_id="c01", direction="asc")], keep="first",
        ))),
        Step(id="s2", op="filter", inputs=["s1"], columns=[], options=Options(filters=filters)),
    ]
    if task_id == "L2-02":
        missing_fields = {"missing_amount": "c06", "missing_region": "c05", "missing_category": "c04"}
        aggregations = [
            _count(name, filters=[Filter(column_id=column, operator="is_null", value=None)])
            for name, column in missing_fields.items()
        ]
        aggregations.append(_count("complete_rows", filters=[_not_null(column) for column in missing_fields.values()]))
        steps.append(Step(id="s3", op="aggregate", inputs=["s2"], columns=[],
                          options=Options(group_by=[], aggregations=aggregations)))
        return _finish_plan(steps, [_field(item.output, "integer", "count") for item in aggregations])

    steps.extend([
        Step(id="s3", op="fillna", inputs=["s2"], columns=[],
             options=Options(fill=[FillRule(column_id="c05", value="未知")])),
        Step(id="s4", op="aggregate", inputs=["s3"], columns=[], options=Options(group_by=["c05"], aggregations=[
            _count("order_count"), _aggregate("total_amount_cny", "sum", "c06"),
        ])),
    ])
    return _finish_plan(
        steps,
        [_field("region", "string", source="c05"), _field("order_count", "integer", "count"),
         _field("total_amount_cny", "decimal", "CNY")],
        order_by=[SortKey(column_id="c05", direction="asc")], key_columns=["region"],
    )


def _nav_calendar_plan(task_id: str, dataset_id: str) -> PlanOut:
    calendar = Calendar(source_step=dataset_id, date_column="c01")
    fields = [_field("asset_id", "string", source="c02"), _field("date", "string", source="c01")]
    if task_id == "L2-04":
        steps = [Step(id="s1", op="calendar_diff", inputs=[dataset_id], columns=[],
                      options=Options(calendar=calendar, date_column="c01", group_by=["c02"]))]
    else:
        cleaning = Cleaning(clean_rule="calendar_neighbor_spike", action="mark", calendar=calendar,
                            date_column="c01", group_by=["c02"], multiplier=1.30)
        steps = [
            Step(id="s1", op="clean", inputs=[dataset_id], columns=["c04"], options=Options(cleaning=cleaning)),
            Step(id="s2", op="filter", inputs=["s1"], columns=[],
                 options=Options(filters=[Filter(column_id="is_spike", operator="eq", value=True)])),
        ]
        fields.append(_field("nav", "decimal", "NAV", source="c04"))
    return _finish_plan(
        steps, fields,
        order_by=[SortKey(column_id="c02", direction="asc"), SortKey(column_id="c01", direction="asc")],
        key_columns=["asset_id", "date"],
    )


def _nav_financial_asof_plan(nav_dataset_id: str, financial_dataset_id: str) -> PlanOut:
    steps = [
        Step(id="s1", op="filter", inputs=[nav_dataset_id], columns=[], options=Options(filters=[
            Filter(column_id="c02", operator="in", value=["A01", "A02"]),
            Filter(column_id="c01", operator="gte", value="2025-01-01"),
            Filter(column_id="c01", operator="lte", value="2025-06-30"),
        ])),
        Step(id="s2", op="align", inputs=["s1", financial_dataset_id], columns=["c02", "c07"],
             options=Options(alignment=Alignment(
                 mode="asof_backward", left_time="c01", right_time="c04", left_keys=["c03"], right_keys=["c01"],
                 keep_unmatched=True, tolerance_calendar_days=30, period_end_override_id=None,
             ))),
        Step(id="s3", op="aggregate", inputs=["s2"], columns=[],
             options=Options(group_by=["c02", "right__c02"], aggregations=[
                 _count("matched_trading_days"), _aggregate("revenue_cny", "min", "right__c07"),
             ])),
    ]
    return _finish_plan(
        steps,
        [_field("asset_id", "string", source="c02"), _field("quarter", "string", source="right__c02", nullable=True),
         _field("matched_trading_days", "integer", "count"), _field("revenue_cny", "decimal", "CNY", nullable=True)],
        order_by=[SortKey(column_id="c02", direction="asc"), SortKey(column_id="right__c02", direction="asc")],
        key_columns=["asset_id", "quarter"],
    )


def _l3_plan(task_id: str, dataset_id: str) -> PlanOut:
    calendar = Calendar(source_step=dataset_id, date_column="c01")
    spike = Cleaning(
        clean_rule="calendar_neighbor_spike", action="remove", calendar=calendar,
        date_column="c01", group_by=["c02"], multiplier=1.30,
    )
    if task_id == "L3-01":
        steps = [
            Step(id="s1", op="filter", inputs=[dataset_id], columns=[],
                 options=Options(filters=[Filter(column_id="c02", operator="eq", value="A01")])),
            Step(id="s2", op="clean", inputs=["s1"], columns=["c04"], options=Options(cleaning=spike)),
            Step(id="s3", op="metric", inputs=["s2"], columns=[], options=Options(
                calendar=calendar, date_column="c01", metrics=[
                    MetricCall(output="cumulative_return", name="cumulative_return", fields=["c04"],
                               auxiliary_outputs=[]),
                    MetricCall(
                        output="annualized_return", name="annualized_return", fields=["c04"],
                        auxiliary_outputs=["trading_day_intervals", "missing_trading_days", "removed_spike_rows"],
                        frequency="daily", periods_per_year=252,
                    ),
                ],
            )),
        ]
        return _finish_plan(steps, [
            _field("cumulative_return", "number", "ratio"),
            _field("annualized_return", "number", "ratio"),
            _field("trading_day_intervals", "integer", "count"),
            _field("missing_trading_days", "integer", "count"),
            _field("removed_spike_rows", "integer", "count"),
        ])
    if task_id == "L3-02":
        steps = [
            Step(id="s1", op="filter", inputs=[dataset_id], columns=[],
                 options=Options(filters=[Filter(column_id="c02", operator="eq", value="A02")])),
            Step(id="s2", op="clean", inputs=["s1"], columns=["c04"], options=Options(cleaning=spike)),
            Step(id="s3", op="metric", inputs=["s2"], columns=[], options=Options(
                calendar=calendar, date_column="c01", metrics=[
                    MetricCall(output="max_drawdown", name="max_drawdown", fields=["c04"],
                               auxiliary_outputs=["peak_date", "trough_date"]),
                ],
            )),
        ]
        return _finish_plan(steps, [
            _field("max_drawdown", "number", "ratio"),
            _field("peak_date", "string"),
            _field("trough_date", "string"),
        ])
    if task_id == "L3-03":
        steps = [
            Step(id="s1", op="filter", inputs=[dataset_id], columns=[],
                 options=Options(filters=[Filter(column_id="c02", operator="eq", value="A03")])),
            Step(id="s2", op="metric", inputs=["s1"], columns=[], options=Options(
                calendar=calendar, date_column="c01", metrics=[
                    MetricCall(
                        output="sharpe_ratio", name="sharpe", fields=["c04"],
                        auxiliary_outputs=["return_days", "return_coverage"],
                        frequency="daily", periods_per_year=252,
                        risk_free=RiskFree(method="already_periodic", column="c07", source_id=dataset_id),
                    ),
                ],
            )),
        ]
        return _finish_plan(steps, [
            _field("sharpe_ratio", "number", "ratio"),
            _field("return_days", "integer", "count"),
            _field("return_coverage", "number", "ratio"),
        ])
    if task_id == "L3-04":
        steps = [
            Step(id="s1", op="period_shift", inputs=[dataset_id], columns=[], options=Options(
                period_shift=PeriodShift(
                    period_column="c02", group_keys=["c01"], unit="quarter", direction="previous",
                    offset=1, columns=["c11"], aliases=["opening_equity"], keep_unmatched=True,
                ),
            )),
            Step(id="s2", op="filter", inputs=["s1"], columns=[], options=Options(filters=[
                Filter(column_id="c02", operator="eq", value="2025Q4"),
                Filter(column_id="c01", operator="in", value=["C01", "C04", "C07"]),
            ])),
            Step(id="s3", op="metric", inputs=["s2"], columns=["c01"], options=Options(metrics=[
                MetricCall(output="roe", name="roe", fields=["c08", "opening_equity", "c11"], auxiliary_outputs=[]),
            ])),
        ]
        return _finish_plan(
            steps, [_field("company_id", "string", source="c01"), _field("roe", "number", "ratio")],
            order_by=[SortKey(column_id="c01", direction="asc")], key_columns=["company_id"],
        )
    if task_id == "L3-05":
        steps = [
            Step(id="s1", op="period_shift", inputs=[dataset_id], columns=[], options=Options(
                period_shift=PeriodShift(
                    period_column="c02", group_keys=["c01"], unit="quarter", direction="previous",
                    offset=4, columns=["c07"], aliases=["prev_year_revenue"], keep_unmatched=True,
                ),
            )),
            Step(id="s2", op="period_shift", inputs=["s1"], columns=[], options=Options(
                period_shift=PeriodShift(
                    period_column="c02", group_keys=["c01"], unit="quarter", direction="previous",
                    offset=1, columns=["c07"], aliases=["prev_quarter_revenue"], keep_unmatched=True,
                ),
            )),
            Step(id="s3", op="filter", inputs=["s2"], columns=[], options=Options(filters=[
                Filter(column_id="c01", operator="eq", value="C03"),
                Filter(column_id="c02", operator="eq", value="2025Q4"),
            ])),
            Step(id="s4", op="aggregate", inputs=["s3"], columns=[], options=Options(group_by=[], aggregations=[
                _aggregate("current_revenue", "min", "c07"),
                _aggregate("base_year_revenue", "min", "prev_year_revenue"),
                _aggregate("base_quarter_revenue", "min", "prev_quarter_revenue"),
            ])),
            Step(id="s5", op="metric", inputs=["s4"], columns=[], options=Options(metrics=[
                MetricCall(output="revenue_yoy", name="relative_change",
                           fields=["current_revenue", "base_year_revenue"], auxiliary_outputs=[]),
                MetricCall(output="revenue_qoq", name="relative_change",
                           fields=["current_revenue", "base_quarter_revenue"], auxiliary_outputs=[]),
            ])),
        ]
        return _finish_plan(steps, [
            _field("revenue_yoy", "number", "ratio"),
            _field("revenue_qoq", "number", "ratio"),
        ])
    steps = [
        Step(id="s1", op="filter", inputs=[dataset_id], columns=[],
             options=Options(filters=[Filter(column_id="c02", operator="eq", value="A01")])),
        Step(id="s2", op="clean", inputs=["s1"], columns=["c04"], options=Options(cleaning=spike)),
        Step(id="s3", op="metric", inputs=["s2"], columns=["c01"], options=Options(
            calendar=calendar, date_column="c01",
            metrics=[MetricCall(output="asset_return", name="period_return", fields=["c04"], auxiliary_outputs=[])],
        )),
        Step(id="s4", op="deduplicate", inputs=[dataset_id], columns=[], options=Options(deduplicate=Deduplication(
            keys=["c01"], order_by=[SortKey(column_id="c02", direction="asc")], keep="first",
        ))),
        Step(id="s5", op="metric", inputs=["s4"], columns=["c01"], options=Options(
            calendar=calendar, date_column="c01",
            metrics=[MetricCall(output="benchmark_return", name="period_return", fields=["c06"], auxiliary_outputs=[])],
        )),
        Step(id="s6", op="align", inputs=["s3", "s5"], columns=["benchmark_return"], options=Options(alignment=Alignment(
            mode="exact", left_time="c01", right_time="c01", left_keys=[], right_keys=[],
            keep_unmatched=False, tolerance_calendar_days=None, period_end_override_id=None,
        ))),
        Step(id="s7", op="metric", inputs=["s6"], columns=[], options=Options(metrics=[
            MetricCall(output="pearson_r", name="pearson_correlation",
                       fields=["asset_return", "right__benchmark_return"], auxiliary_outputs=["paired_days"]),
        ])),
    ]
    return _finish_plan(steps, [
        _field("pearson_r", "number", "ratio"),
        _field("paired_days", "integer", "count"),
    ])


def _l4_plan(task_id: str, dataset_id: str) -> PlanDecision:
    if task_id == "L4-01":
        return TerminalDecision(
            route="decision",
            decision=BoundaryPair(status="refused", reason_code="missing_field"),
            detail_ids=["customer_age"],
        )
    if task_id == "L4-02":
        return TerminalDecision(
            route="decision",
            decision=BoundaryPair(status="refused", reason_code="unsupported_forecast"),
            detail_ids=[],
        )
    if task_id == "L4-05":
        return TerminalDecision(
            route="decision",
            decision=BoundaryPair(status="clarification", reason_code="ambiguous_metric"),
            detail_ids=["comparison_metric", "time_window", "risk_preference"],
        )
    if task_id == "L4-03":
        steps = [
            Step(id="s1", op="filter", inputs=[dataset_id], columns=[], options=Options(filters=[
                *_order_dates("2026-01-01", "2026-01-31"),
                Filter(column_id="c05", operator="eq", value="华东"),
                _refund(0),
                _not_null("c06"),
            ])),
            Step(id="s2", op="aggregate", inputs=["s1"], columns=[], options=Options(group_by=[], aggregations=[
                _count("matched_rows"),
                _aggregate("average_amount_cny", "mean", "c06"),
            ])),
        ]
        return PlanOut(
            route="dsl", steps=steps,
            boundary=BoundaryRule(
                when="empty_rows", step_id="s1", observed_field=None,
                outcome=BoundaryPair(status="empty", reason_code="no_matching_rows"),
            ),
            result=OutputSpec(
                kind="scalar", source="s2",
                fields=[
                    _field("matched_rows", "integer", "count"),
                    _field("average_amount_cny", "number", "CNY", nullable=True),
                ],
                key_columns=[], order_by=[], chart=None,
            ),
        )
    if task_id == "L4-04":
        steps = [
            Step(id="s1", op="period_shift", inputs=[dataset_id], columns=[], options=Options(
                period_shift=PeriodShift(
                    period_column="c02", group_keys=["c01"], unit="quarter", direction="previous",
                    offset=1, columns=["c11"], aliases=["opening_equity"], keep_unmatched=True,
                ),
            )),
            Step(id="s2", op="filter", inputs=["s1"], columns=[], options=Options(filters=[
                Filter(column_id="c01", operator="eq", value="C10"),
                Filter(column_id="c02", operator="eq", value="2025Q4"),
            ])),
            Step(id="s3", op="aggregate", inputs=["s2"], columns=[], options=Options(group_by=[], aggregations=[
                _aggregate("net_income", "min", "c08"),
                _aggregate("opening_equity_cny", "min", "opening_equity"),
                _aggregate("closing_equity_cny", "min", "c11"),
            ])),
            Step(id="s4", op="metric", inputs=["s3"], columns=["opening_equity_cny", "closing_equity_cny"],
                 options=Options(metrics=[
                     MetricCall(
                         output="roe", name="roe",
                         fields=["net_income", "opening_equity_cny", "closing_equity_cny"],
                         auxiliary_outputs=["average_equity_cny"],
                     ),
                 ])),
        ]
        return PlanOut(
            route="dsl", steps=steps,
            boundary=BoundaryRule(
                when="zero_average_equity", step_id="s4", observed_field="average_equity_cny",
                outcome=BoundaryPair(status="undefined", reason_code="zero_denominator"),
            ),
            result=OutputSpec(
                kind="scalar", source="s4",
                fields=[
                    _field("roe", "number", "ratio", nullable=True),
                    _field("average_equity_cny", "decimal", "CNY"),
                    _field("opening_equity_cny", "decimal", "CNY"),
                    _field("closing_equity_cny", "decimal", "CNY"),
                ],
                key_columns=[], order_by=[], chart=None,
            ),
        )
    steps = [
        Step(id="s1", op="filter", inputs=[dataset_id], columns=[], options=Options(filters=[
            Filter(column_id="c01", operator="eq", value="C01"),
            Filter(column_id="c02", operator="eq", value="2024Q1"),
            Filter(column_id="c04", operator="lte", value="2024-03-31"),
        ])),
        Step(id="s2", op="aggregate", inputs=["s1"], columns=[], options=Options(group_by=[], aggregations=[
            _aggregate("net_income_cny", "min", "c08"),
        ])),
    ]
    return PlanOut(
        route="dsl", steps=steps,
        boundary=BoundaryRule(
            when="no_filing_at_cutoff", step_id="s1", observed_field=None,
            outcome=BoundaryPair(status="unavailable", reason_code="no_published_report"),
        ),
        result=OutputSpec(
            kind="scalar", source="s2",
            fields=[_field("net_income_cny", "decimal", "CNY", nullable=True)],
            key_columns=[], order_by=[], chart=None,
        ),
    )


class L1FixturePlanner:
    _task_by_question = _TASK_BY_QUESTION
    model_metadata = staticmethod(offline_model_metadata)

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
    ) -> PlanDecision:
        question = _normalize_question(plan_in.question)
        task_id = task_id or self._task_id or self._task_by_question.get(question) or question.upper()
        plan = self._build_plan(task_id, plan_in)
        recover = retry_index >= 1 and bool(retry_feedback)
        if task_id in self._always_invalid_task_ids or (task_id in self._fault_task_ids and not recover):
            if isinstance(plan, TerminalDecision):
                bad_details = ["unexpected_detail"] if plan.decision.reason_code == "unsupported_forecast" else []
                return plan.model_copy(update={"detail_ids": bad_details})
            first_step = plan.steps[0]
            if first_step.op == "filter":
                first_step.options.filters[0].column_id = "c99"
            else:
                first_step.columns = ["c99"]
        return plan

    def _build_plan(self, task_id: str, plan_in: PlanIn) -> PlanDecision:
        if task_id not in _QUESTIONS:
            raise PlanValidationError("POLICY_DENIED", "No M1 fixture matches the question")
        return _l1_plan(task_id, _dataset_for_layout(_REQUIRED_COLUMNS[task_id], plan_in))


class M2FixturePlanner(L1FixturePlanner):
    _task_by_question = {**_TASK_BY_QUESTION, **_L2_TASK_BY_QUESTION}

    @staticmethod
    def matches_l2_question(question: str) -> bool:
        normalized = _normalize_question(question)
        return normalized in _L2_TASK_BY_QUESTION or normalized.upper() in _L2_QUESTIONS

    def _build_plan(self, task_id: str, plan_in: PlanIn) -> PlanDecision:
        if task_id in _QUESTIONS:
            return super()._build_plan(task_id, plan_in)
        if task_id not in _L2_QUESTIONS:
            raise PlanValidationError("POLICY_DENIED", "No M2 fixture matches the question")
        dataset_id = _dataset_for_layout(_L2_REQUIRED_COLUMNS[task_id], plan_in)
        if task_id == "L2-01":
            return _duplicate_orders_plan(dataset_id)
        if task_id in {"L2-02", "L2-03"}:
            return _deduplicated_orders_plan(task_id, dataset_id)
        if task_id in {"L2-04", "L2-05"}:
            return _nav_calendar_plan(task_id, dataset_id)
        financial_dataset_id = _dataset_for_layout(_ASOF_FINANCIAL_COLUMNS, plan_in)
        return _nav_financial_asof_plan(dataset_id, financial_dataset_id)


class M3FixturePlanner(M2FixturePlanner):
    _task_by_question = {**_TASK_BY_QUESTION, **_L2_TASK_BY_QUESTION, **_L3_TASK_BY_QUESTION, **_L4_TASK_BY_QUESTION}

    @staticmethod
    def matches_m3_question(question: str) -> bool:
        normalized = _normalize_question(question)
        return (
            normalized in _L3_TASK_BY_QUESTION
            or normalized in _L4_TASK_BY_QUESTION
            or normalized.upper() in _L3_QUESTIONS
            or normalized.upper() in _L4_QUESTIONS
        )

    def _build_plan(self, task_id: str, plan_in: PlanIn) -> PlanDecision:
        if task_id in _QUESTIONS or task_id in _L2_QUESTIONS:
            return super()._build_plan(task_id, plan_in)
        if task_id in _L3_QUESTIONS:
            dataset_id = _dataset_for_layout(_L3_REQUIRED_COLUMNS[task_id], plan_in)
            return _l3_plan(task_id, dataset_id)
        if task_id in _L4_QUESTIONS:
            dataset_id = _dataset_for_layout(_L4_REQUIRED_COLUMNS[task_id], plan_in)
            return _l4_plan(task_id, dataset_id)
        raise PlanValidationError("POLICY_DENIED", "No M3 fixture matches the question")
