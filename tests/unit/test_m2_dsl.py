import csv
import json
import shutil
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from agent_app.dsl.validator import PlanValidationError, validate_plan
from agent_app.planner.fixtures import M2FixturePlanner
from agent_app.runtime_core import dsl_engine
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox.collector import collect_outputs
from agent_app.sandbox.dsl_runner import DslRunOutcome
from agent_app.sandbox.profile_runner import project_columns_for_plan
from agent_app.schemas import Context, Dataset, PlanIn, PlanOut, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv
from agent_app.synthesize.templates import synthesize_answer
from agent_app.verify.verifier import VerificationError, verify_and_publish


DATA = Path(__file__).resolve().parents[2] / "benchmark" / "data"
ORDERS = DATA / "retail_orders.csv"
NAV = DATA / "nav_daily.csv"
FINANCIALS = DATA / "corp_financials.csv"


def _read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def _step(step_id, op, *inputs, columns=(), **options):
    return {"id": step_id, "op": op, "inputs": list(inputs), "columns": list(columns), "options": options}


def _field(name, source, kind, *, unit=None, nullable=False):
    return {"field": name, "source_field": source, "type": kind, "unit": unit, "nullable": nullable}


def _plan(steps, fields, *, keys=(), order_by=()):
    return PlanOut.model_validate({
        "route": "dsl", "steps": steps, "boundary": None,
        "result": {
            "kind": "table" if keys else "scalar", "source": steps[-1]["id"],
            "fields": fields, "key_columns": list(keys), "chart": None,
            "order_by": [{"column_id": column, "direction": "asc"} for column in order_by],
        },
    })


def _predicate(column, op, value=None):
    return {"column_id": column, "operator": op, "value": value}


def _aggregation(output, reducer, column=None, *, filters=()):
    return {
        "output": output, "reducer": reducer, "column": column,
        "count_mode": "rows" if reducer == "count" else None,
        "filters": list(filters), "quantile": None,
    }


@pytest.fixture
def m2_run(tmp_path):
    def run(plan, *paths, authorized_period_end_overrides=frozenset()):
        store = RunStore(tmp_path / "runs.sqlite")
        store.init_db()
        in_dir, out_dir = tmp_path / "in", tmp_path / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        profiles, records = {}, []
        for path in paths:
            dataset_id = path.stem
            record = ingest_csv(path, store, tmp_path / "snapshots", session_id="session", dataset_id=dataset_id)
            records.append(record)
            staged_path = in_dir / path.name
            shutil.copyfile(record.stored_path, staged_path)
            profiles[dataset_id] = ProfileOut.model_validate(
                profile_csv_path(staged_path, dataset_id=dataset_id, profile_id=f"profile_{dataset_id}")
            )
        context = Context(
            run_id="run_m2", policy_id="m2", datasets=[record.dataset for record in records],
            remaining_ms=100_000, plan_retry_count=0, heal_count=0,
        )
        validated = validate_plan(
            plan, ctx=context, profiles=profiles, authorized_period_end_overrides=authorized_period_end_overrides,
        )
        store.create_run(context.run_id, session_id="session")
        dsl_engine.execute_dsl_job({
            "mode": "dsl_run", "run_id": context.run_id, "plan": plan.model_dump(mode="json"),
            "plan_sha256": validated.plan_sha256, "basis_card": validated.basis_card.model_dump(mode="json"),
            "datasets": [dataset.model_dump(mode="json") for dataset in context.datasets],
            "profiles": {name: profile.model_dump(mode="json") for name, profile in profiles.items()},
        }, in_dir, out_dir)
        outcome = DslRunOutcome(
            context.run_id, "sha256:" + "b" * 64, collect_outputs(out_dir, tmp_path),
            20.0, 5.0, 10.0, 2.0, 3.0, plan_sha256=validated.plan_sha256,
            dataset_identities=tuple((record.dataset, record.version) for record in records),
        )
        bundle = verify_and_publish(
            outcome, validated=validated, dataset_records=records, published_root=tmp_path / "published", store=store,
        )
        answer = synthesize_answer(bundle)
        assert store.get_run(context.run_id)["status"] == "SUCCEEDED"
        assert answer.status == "completed"
        assert answer.published.verification_level == "verified_dsl"
        assert bundle.manifest.warnings == answer.published.warning_codes == validated.basis_card.warning_codes
        assert answer.blocks[0].claim_id == "basis"
        assert len(answer.blocks[0].text) < 800
        return bundle, answer

    return run


def _deduplicate_orders():
    return _step(
        "dedup", "deduplicate", "retail_orders",
        deduplicate={"keys": ["c02"], "order_by": [{"column_id": "c01", "direction": "asc"}], "keep": "first"},
    )


def _order_year_filter(*additional):
    return _step(
        "orders_2025", "filter", "dedup",
        filters=[
            _predicate("c03", "gte", "2025-01-01"), _predicate("c03", "lt", "2026-01-01"), *additional,
        ],
    )


def _retained_orders_2025():
    grouped = defaultdict(list)
    for row in _read_rows(ORDERS):
        grouped[row["order_id"]].append(row)
    retained = (min(rows, key=lambda row: int(row["ingest_seq"])) for rows in grouped.values())
    return [row for row in retained if row["order_date"].startswith("2025-")]


def test_l2_01_order_duplicate_counts_use_intermediate_aggregate_and_difference(m2_run):
    plan = _plan([
        _step("by_order", "aggregate", "retail_orders", group_by=["c02"],
              aggregations=[_aggregation("occurrences", "count")]),
        _step("totals", "aggregate", "by_order", group_by=[], aggregations=[
            _aggregation("duplicate_order_ids", "count", filters=[_predicate("occurrences", "gt", 1)]),
            _aggregation("raw_rows", "sum", "occurrences"),
            _aggregation("retained_rows", "count"),
        ]),
        _step("duplicates", "metric", "totals", columns=["duplicate_order_ids", "retained_rows"], metrics=[{
            "name": "difference", "output": "removable_rows",
            "fields": ["raw_rows", "retained_rows"], "auxiliary_outputs": [],
        }]),
    ], [
        _field("duplicate_order_ids", "duplicate_order_ids", "integer", unit="count"),
        _field("removable_rows", "removable_rows", "integer", unit="count"),
        _field("retained_rows", "retained_rows", "integer", unit="count"),
    ])

    bundle, answer = m2_run(plan, ORDERS)

    frequencies = Counter(row["order_id"] for row in _read_rows(ORDERS))
    retained = len(frequencies)
    assert retained > dsl_engine.MAX_OUTPUT_ROWS
    assert bundle.scalar_fields == {
        "duplicate_order_ids": {"value": sum(count > 1 for count in frequencies.values()), "unit": "count"},
        "removable_rows": {"value": sum(frequencies.values()) - retained, "unit": "count"},
        "retained_rows": {"value": retained, "unit": "count"},
    }
    facts = {item.metric_id: item for item in bundle.manifest.metrics}
    assert facts["duplicate_order_ids"].row_count == bundle.scalar_fields["duplicate_order_ids"]["value"]
    assert facts["removable_rows"].row_count == facts["retained_rows"].row_count == retained
    assert any(
        f"removable_rows 为 {bundle.scalar_fields['removable_rows']['value']} count" in block.text
        for block in answer.blocks[1:]
    )
    assert "分组为 c02 → 全表汇总" in answer.blocks[0].text


def test_l2_02_missing_counts_use_independent_per_item_filters_after_deduplication(m2_run):
    predicates = {
        "missing_amount": [_predicate("c06", "is_null")],
        "missing_region": [_predicate("c05", "is_null")],
        "missing_category": [_predicate("c04", "is_null")],
        "complete_rows": [_predicate(column, "is_not_null") for column in ("c06", "c05", "c04")],
    }
    plan = _plan([
        _deduplicate_orders(), _order_year_filter(),
        _step("missing", "aggregate", "orders_2025", group_by=[], aggregations=[
            _aggregation(name, "count", filters=filters) for name, filters in predicates.items()
        ]),
    ], [_field(name, name, "integer", unit="count") for name in predicates])

    bundle, answer = m2_run(plan, ORDERS)

    retained = _retained_orders_2025()
    required = ("amount_cny", "region", "category")
    values = {"complete_rows": sum(all(row[column] for column in required) for row in retained)}
    values.update({
        metric: sum(not row[column] for row in retained)
        for metric, column in zip(tuple(predicates)[:3], required, strict=True)
    })
    assert bundle.scalar_fields == {name: {"value": value, "unit": "count"} for name, value in values.items()}
    basis = bundle.manifest.basis_card
    assert basis.deduplication == plan.steps[0].options.deduplicate
    assert {item.output: [predicate.model_dump() for predicate in item.filters]
            for item in basis.per_item_filters} == predicates
    assert "去重" in answer.blocks[0].text


def test_l2_03_regional_totals_fill_missing_region_after_deduplication(m2_run):
    plan = _plan([
        _deduplicate_orders(), _order_year_filter(_predicate("c07", "eq", 0), _predicate("c06", "is_not_null")),
        _step("filled", "fillna", "orders_2025", fill=[{"column_id": "c05", "value": "未知"}]),
        _step("by_region", "aggregate", "filled", group_by=["c05"], aggregations=[
            _aggregation("order_count", "count"), _aggregation("total_amount_cny", "sum", "c06"),
        ]),
    ], [
        _field("region", "c05", "string"), _field("order_count", "order_count", "integer", unit="count"),
        _field("total_amount_cny", "total_amount_cny", "decimal", unit="CNY"),
    ], keys=["region"], order_by=["region"])

    bundle, _ = m2_run(plan, ORDERS)

    amounts = defaultdict(list)
    for row in _retained_orders_2025():
        if row["is_refunded"] == "0" and row["amount_cny"]:
            amounts[row["region"] or "未知"].append(Decimal(row["amount_cny"]))
    assert "未知" in amounts
    assert bundle.table_data["rows"] == [
        {"region": region, "order_count": len(values), "total_amount_cny": format(sum(values), ".2f")}
        for region, values in sorted(amounts.items())
    ]
    assert bundle.table_data["units"] == {"order_count": "count", "total_amount_cny": "CNY"}


def test_l2_04_calendar_difference_publishes_an_empty_units_map(m2_run):
    plan = _plan([
        _step("calendar", "select", "nav_daily", columns=["c01"]),
        _step("missing", "calendar_diff", "nav_daily", group_by=["c02"], date_column="c01",
              calendar={"source_step": "calendar", "date_column": "c01"}),
    ], [_field("asset_id", "c02", "string"), _field("date", "c01", "string")],
        keys=["asset_id", "date"], order_by=["asset_id", "date"])

    bundle, answer = m2_run(plan, NAV)

    row_keys = {(row["asset_id"], row["date"]) for row in _read_rows(NAV)}
    calendar = {day for _, day in row_keys}
    expected = [
        {"asset_id": asset, "date": day}
        for asset in sorted({asset for asset, _ in row_keys})
        for day in sorted(calendar)
        if (asset, day) not in row_keys
    ]
    assert expected
    assert bundle.table_data["rows"] == expected
    assert bundle.table_data["units"] == {}
    assert answer.blocks[1].claim_id == "table_summary"


def test_l2_05_marks_and_publishes_the_exact_nav_spike_rows(m2_run):
    plan = _plan([
        _step("marked", "clean", "nav_daily", columns=["c04"], cleaning={
            "clean_rule": "calendar_neighbor_spike", "action": "mark",
            "calendar": {"source_step": "nav_daily", "date_column": "c01"},
            "date_column": "c01", "group_by": ["c02"], "multiplier": 1.30,
        }),
        _step("spikes", "filter", "marked", filters=[_predicate("is_spike", "eq", True)]),
    ], [
        _field("asset_id", "c02", "string"), _field("date", "c01", "string"),
        _field("nav", "c04", "decimal", unit="NAV"),
    ], keys=["asset_id", "date"], order_by=["asset_id", "date"])

    bundle, _ = m2_run(plan, NAV)

    rows = _read_rows(NAV)
    calendar = sorted({row["date"] for row in rows})
    values = {(row["asset_id"], row["date"]): Decimal(row["nav"]) for row in rows}
    expected = []
    for asset in sorted({row["asset_id"] for row in rows}):
        for previous, current, following in zip(calendar, calendar[1:], calendar[2:]):
            observed = [values.get((asset, day)) for day in (previous, current, following)]
            if None not in observed:
                before, candidate, after = observed
                if min(before, after) > 0 and 10 * candidate > 13 * max(before, after):
                    expected.append({"asset_id": asset, "date": current, "nav": format(candidate, ".6f")})
    assert expected
    assert bundle.table_data["rows"] == expected


@pytest.mark.parametrize(("financial_count", "max_columns"), [(12, 24), (7, 30)])
def test_l2_06_projection_reserves_columns_for_both_datasets(financial_count, max_columns):
    nav = ProfileOut.model_validate(profile_csv_path(NAV, dataset_id="nav_daily", profile_id="prof_nav"))
    financials = ProfileOut.model_validate(
        profile_csv_path(FINANCIALS, dataset_id="corp_financials", profile_id="prof_financials")
    )
    nav_columns = nav.columns + [
        nav.columns[0].model_copy(update={"id": f"c{index:02d}", "label": f"noise_{index}"})
        for index in range(8, 28)
    ]
    financial_columns = financials.columns[:financial_count]
    projected = project_columns_for_plan(
        [*nav_columns, *financial_columns], "L2-06", max_columns=max_columns,
    )

    assert len(nav_columns) == 27
    assert projected == [*nav_columns[:24 - financial_count], *financial_columns]
    context = Context(
        run_id="run_m2", policy_id="m2",
        datasets=[
            Dataset(id=profile.dataset_id, sha256="a" * 64, sheet=None, parser_profile_id="csv_utf8_v1")
            for profile in (nav, financials)
        ],
        remaining_ms=100_000, plan_retry_count=0, heal_count=0,
    )
    plan = M2FixturePlanner().propose_plan(PlanIn(
        ctx=context, question="L2-06", available_columns=projected, catalog_id="m1",
    ))
    assert plan.steps[0].inputs == ["nav_daily"]
    assert plan.steps[1].inputs == ["s1", "corp_financials"]


def test_l2_06_backward_alignment_publishes_two_dataset_basis_and_nullable_groups(m2_run):
    plan = _plan([
        _step("nav_h1", "filter", "nav_daily", filters=[
            _predicate("c02", "in", ["A01", "A02"]),
            _predicate("c01", "gte", "2025-01-01"), _predicate("c01", "lte", "2025-06-30"),
        ]),
        _step("reports", "align", "nav_h1", "corp_financials", columns=["c02", "c07"], alignment={
            "mode": "asof_backward", "left_time": "c01", "right_time": "c04", "left_keys": ["c03"],
            "right_keys": ["c01"], "keep_unmatched": True, "tolerance_calendar_days": 30,
            "period_end_override_id": None,
        }),
        _step("by_quarter", "aggregate", "reports", group_by=["c02", "right__c02"], aggregations=[
            _aggregation("matched_trading_days", "count"), _aggregation("revenue", "max", "right__c07"),
        ]),
    ], [
        _field("asset_id", "c02", "string"), _field("quarter", "right__c02", "string", nullable=True),
        _field("matched_trading_days", "matched_trading_days", "integer", unit="count"),
        _field("revenue_cny", "revenue", "decimal", unit="CNY", nullable=True),
    ], keys=["asset_id", "quarter"], order_by=["asset_id", "quarter"])

    bundle, answer = m2_run(plan, NAV, FINANCIALS)

    filings = _read_rows(FINANCIALS)
    matches = Counter()
    revenue_by_group = {}
    for row in _read_rows(NAV):
        asset, day = row["asset_id"], row["date"]
        if asset not in {"A01", "A02"} or not "2025-01-01" <= day <= "2025-06-30":
            continue
        as_of = date.fromisoformat(day)
        eligible = [
            report for report in filings
            if report["company_id"] == row["company_id"]
            and 0 <= (as_of - date.fromisoformat(report["published_at"])).days <= 30
        ]
        latest = max(eligible, key=lambda report: report["published_at"], default=None)
        quarter = latest["quarter"] if latest else None
        if latest:
            revenue_by_group[asset, quarter] = Decimal(latest["revenue_cny"])
        matches[asset, quarter] += 1
    actual = bundle.table_data["rows"]
    assert [(row["asset_id"], row["quarter"]) for row in actual] == sorted(
        matches, key=lambda key: (key[0], key[1] is None, key[1] or "")
    )
    assert {(row["asset_id"], row["quarter"]): row["matched_trading_days"] for row in actual} == matches
    assert {(row["asset_id"], row["quarter"]): Decimal(row["revenue_cny"])
            for row in actual if row["quarter"] is not None} == revenue_by_group
    assert {row["asset_id"] for row in actual if row["quarter"] is None and row["revenue_cny"] is None} == {
        "A01", "A02",
    }
    assert len(bundle.manifest.dataset_hashes) == 2
    assert [entry["id"] for entry in bundle.replay_manifest["datasets"]] == ["nav_daily", "corp_financials"]
    assert bundle.manifest.basis_card.alignment == plan.steps[1].options.alignment
    assert "asof_backward" in answer.blocks[0].text


def _csv(tmp_path, name, content):
    path = tmp_path / f"{name}.csv"
    path.write_text(content, encoding="utf-8")
    return path


def _align(*inputs, mode="asof_backward", right_time="c02", override=None,
           tolerance=30, keep_unmatched=True, left_keys=("c01",), right_keys=("c01",),
           columns=("c03",)):
    return _step("aligned", "align", *inputs, columns=columns, alignment={
        "mode": mode, "left_time": "c02", "right_time": right_time,
        "left_keys": list(left_keys), "right_keys": list(right_keys),
        "keep_unmatched": keep_unmatched,
        "tolerance_calendar_days": tolerance if mode == "asof_backward" else None,
        "period_end_override_id": override,
    })


@pytest.mark.parametrize(
    ("projection", "right_time", "override", "authorized", "error"),
    [
        (False, "c03", None, False, "must use published_at"),
        (True, "c03", None, False, "must use published_at"),
        (True, "c03", "approved", False, "is not authorized"),
        (False, "c04", "approved", False, "only permitted for period_end asof_backward"),
        (True, "c03", "approved", True, None),
        (False, "c04", "approved", True, "only permitted for period_end asof_backward"),
    ],
)
def test_financial_asof_override_is_explicit_and_audited(
    m2_run, tmp_path, projection, right_time, override, authorized, error,
):
    left = _csv(tmp_path, "observations", "company_id,date\nC01,2024-04-04\n")
    right = FINANCIALS
    steps = []
    if projection:
        steps.extend([
            _step("projected", "select", right.stem, columns=["c01", "c02", "c03"]),
            _step("sorted", "sort", "projected", order_by=[{"column_id": "c03", "direction": "asc"}]),
        ])
    steps.append(_align(
        left.stem, steps[-1]["id"] if steps else right.stem, right_time=right_time,
        override=override, columns=["c02"],
    ))
    plan = _plan(steps, [
        _field("company", "c01", "string"),
        _field("quarter", "right__c02", "string", nullable=True),
    ], keys=["company"])
    kwargs = {"authorized_period_end_overrides": frozenset({"approved"} if authorized else ())}
    if error:
        with pytest.raises(PlanValidationError, match=error) as exc:
            m2_run(plan, left, right, **kwargs)
        assert exc.value.code == "POLICY_DENIED"
        return

    bundle, answer = m2_run(plan, left, right, **kwargs)
    assert bundle.manifest.basis_card.warning_codes == bundle.manifest.warnings == ["look_ahead_override"]
    assert "警告：look_ahead_override" in answer.blocks[0].text
    assert bundle.table_data["rows"] == [{"company": "C01", "quarter": "2024Q1"}]


@pytest.mark.parametrize(("mode", "right_time"), [
    ("exact", "c02"),
    ("asof_backward", "c04"),
    ("exact", "c03"),
])
def test_financial_alignment_checks_full_profile_after_projection(m2_run, tmp_path, mode, right_time):
    left = _csv(tmp_path, "left", "key,date\na,2025-01-04\n")
    right = _csv(tmp_path, "right", "key,period_end,published_at,prepared_at\n"
                 "a,2025-01-01,2025-01-04,2025-01-03\n")
    plan = _plan([
        _step("projected", "select", "right", columns=["c01", right_time]),
        _align("left", "projected", mode=mode, right_time=right_time, columns=["c01"]),
    ], [_field("key", "c01", "string"), _field("matched", "right__c01", "string")], keys=["key"])
    if right_time == "c03":
        bundle, _ = m2_run(plan, left, right)
        assert bundle.table_data["rows"] == [{"key": "a", "matched": "a"}]
    else:
        with pytest.raises(PlanValidationError, match="Financial alignment must use published_at") as exc:
            m2_run(plan, left, right)
        assert exc.value.code == "POLICY_DENIED"


def test_financial_alignment_rejects_date_originating_in_another_feeding_dataset(m2_run, tmp_path):
    left = _csv(tmp_path, "left", "key,date\na,2025-01-04\n")
    right = _csv(tmp_path, "right", "key,period_end,published_at\na,2025-01-01,2025-01-04\n")
    plan = _plan([
        {**_align("left", "right", mode="exact", right_time="c03", columns=["c03"]), "id": "joined"},
        _step("projected", "select", "joined", columns=["c01", "c02"]),
        _align("left", "projected", mode="exact", columns=["c01"]),
    ], [_field("key", "c01", "string")], keys=["key"])
    with pytest.raises(PlanValidationError, match="Financial alignment must use published_at") as exc:
        m2_run(plan, left, right)
    assert exc.value.code == "POLICY_DENIED"


@pytest.mark.parametrize(("financial", "reducer", "filtered", "expected"), [
    (True, "min", False, None),
    (True, "max", False, [None, 30]),
    (True, "max", True, None),
    (False, "min", False, [30, 30]),
])
def test_asof_alignment_uses_latest_group_disclosure(m2_run, tmp_path, financial, reducer, filtered, expected):
    left = _csv(tmp_path, "left", "company_id,observed_on\nA,2024-07-15\nA,2024-07-20\n")
    date_labels = "period_end,published_at" if financial else "other_date,available_on"
    right = _csv(
        tmp_path, "right", f"company_id,{date_labels},revenue\n"
        "A,2024-06-30,2024-07-10,10\nA,2024-06-30,2024-07-20,20\n",
    )
    filters = [_predicate("c04", "eq", 10)] if filtered else []
    plan = _plan([
        _step("totals", "aggregate", "right", group_by=["c01"], aggregations=[
            _aggregation("filing_date", reducer, "c03", filters=filters), _aggregation("revenue", "sum", "c04"),
        ]),
        _align("left", "totals", right_time="filing_date", columns=["revenue"]),
    ], [
        _field("observed_on", "c02", "string"), _field("revenue", "right__revenue", "integer", nullable=True),
    ], keys=["observed_on"], order_by=["observed_on"])

    if expected is None:
        with pytest.raises(PlanValidationError, match="Financial alignment must use published_at") as exc:
            m2_run(plan, left, right)
        assert exc.value.code == "POLICY_DENIED"
    else:
        bundle, _ = m2_run(plan, left, right)
        assert [row["revenue"] for row in bundle.table_data["rows"]] == expected


@pytest.mark.parametrize("latest_disclosure", [date(2024, 7, 20), None])
def test_runtime_alignment_skips_groups_with_late_or_unknown_disclosures(latest_disclosure):
    left = dsl_engine._Table(
        {"observed_on": "date"}, [dsl_engine._Row({"observed_on": date(2024, 7, 15)})],
    )
    period_end = date(2024, 6, 30)
    first_disclosure = date(2024, 7, 10)
    right = dsl_engine._Table({"period_end": "date", "published_at": "date", "revenue": "integer"}, [
        dsl_engine._Row(
            {"period_end": period_end, "published_at": first_disclosure, "revenue": 10},
            published_at=first_disclosure,
        ),
        dsl_engine._Row(
            {"period_end": period_end, "published_at": latest_disclosure, "revenue": 20},
            published_at=latest_disclosure,
        ),
    ], has_published_at=True, has_period_end=True)
    totals = dsl_engine._aggregate(right, {"group_by": [], "aggregations": [
        _aggregation("filing_date", "min", "published_at"), _aggregation("revenue", "sum", "revenue"),
    ]}, group_limit=1)
    aligned, matched = dsl_engine._align(left, totals, ["revenue"], {
        "mode": "asof_backward", "left_time": "observed_on", "right_time": "filing_date",
        "left_keys": [], "right_keys": [], "keep_unmatched": True, "tolerance_calendar_days": 30,
        "period_end_override_id": None,
    })

    assert matched == 0
    assert aligned.rows[0].cells["right__revenue"] is None


@pytest.mark.parametrize("override", [None, "approved"])
def test_nonfinancial_alignment_uses_event_date_with_later_publication(m2_run, tmp_path, override):
    left = _csv(tmp_path, "left", "key,observed_on\na,2024-07-10\n")
    right = _csv(tmp_path, "right", "key,event_date,published_at,value\na,2024-07-10,2024-07-20,10\n")
    mode = "asof_backward" if override else "exact"
    plan = _plan([_align("left", "right", mode=mode, override=override, columns=["c04"])], [
        _field("key", "c01", "string"), _field("value", "right__c04", "integer", nullable=True),
    ], keys=["key"])

    if override:
        with pytest.raises(PlanValidationError, match="only permitted for period_end asof_backward") as exc:
            m2_run(plan, left, right, authorized_period_end_overrides=frozenset({override}))
        assert exc.value.code == "POLICY_DENIED"
        return

    bundle, _ = m2_run(plan, left, right)

    assert bundle.table_data["rows"] == [{"key": "a", "value": 10}]


@pytest.mark.parametrize("mode", ["exact", "asof_backward"])
def test_align_rejects_equal_right_instants(m2_run, tmp_path, mode):
    left = _csv(tmp_path, "left", "key,time\n1,2025-01-01T00:00:00+00:00\n")
    right = _csv(tmp_path, "right", "key,time,value\n"
                 "1.0,2025-01-01T01:00:00+01:00,10\n1.00,2025-01-01T00:00:00+00:00,12\n")
    plan = _plan([_align("left", "right", mode=mode)], [_field("key", "c01", "integer")], keys=["key"])
    message = "Exact align matched multiple right rows" if mode == "exact" else "Ambiguous right rows"
    with pytest.raises(dsl_engine.DslExecutionError, match=message):
        m2_run(plan, left, right)


@pytest.mark.parametrize(
    ("mode", "keep_unmatched", "keyed", "expected"),
    [
        ("asof_backward", True, True, {1: 10, 2: 10, 3: None, 4: None, 5: 10, 6: None}),
        ("asof_backward", False, True, {1: 10, 2: 10, 5: 10}),
        ("exact", True, True, {1: None, 2: None, 3: None, 4: None, 5: 10, 6: None}),
        ("exact", False, False, {3: 10, 5: 10}),
    ],
)
def test_align_numeric_keys_instant_tolerance_and_nulls(m2_run, tmp_path, mode, keep_unmatched, keyed, expected):
    left = _csv(tmp_path, "left", "key,time,id\n"
                "1,2025-02-01T01:00:00+01:00,1\n"
                "1,2025-02-01T00:00:01+00:00,2\n"
                ",2025-01-02T00:00:00+00:00,3\n"
                "1,,4\n"
                "1,2025-01-02T00:00:00+00:00,5\n"
                "2,2025-01-01T00:00:00+00:00,6\n")
    right = _csv(tmp_path, "right", "key,time,value\n"
                 "1.0,2025-01-01T19:00:00-05:00,10\n"
                 "1.0,,30\n"
                 ",2025-01-01T23:00:00+00:00,40\n")
    keys = ["c01"] if keyed else []
    plan = _plan([_align("left", "right", mode=mode, keep_unmatched=keep_unmatched,
                         left_keys=keys, right_keys=keys)], [
        _field("id", "c03", "integer"), _field("value", "right__c03", "integer", nullable=True),
    ], keys=["id"])
    bundle, _ = m2_run(plan, left, right)
    assert {row["id"]: row["value"] for row in bundle.table_data["rows"]} == expected


@pytest.mark.parametrize(("tolerance", "expected"), [(30, 10), (29, None)])
def test_asof_tolerance_uses_utc_calendar_days(m2_run, tmp_path, tolerance, expected):
    left = _csv(tmp_path, "left", "key,time\na,2025-05-31T01:00:00+10:00\n")
    right = _csv(tmp_path, "right", "key,time,value\na,2025-04-30T09:00:00+00:00,10\n")
    plan = _plan([_align("left", "right", tolerance=tolerance)], [
        _field("key", "c01", "string"), _field("value", "right__c03", "integer", nullable=True),
    ], keys=["key"])
    bundle, _ = m2_run(plan, left, right)
    assert bundle.table_data["rows"] == [{"key": "a", "value": expected}]


def test_asof_same_day_tolerance_and_null_match_audit(m2_run, tmp_path):
    left = _csv(tmp_path, "left", "key,time\na,2025-04-30T12:00:00+00:00\n"
                "b,2025-04-30T09:00:00+00:00\nc,2025-04-30T12:00:00+00:00\n")
    right = _csv(tmp_path, "right", "key,time,value\na,2025-04-30T09:00:00+00:00,\n"
                 "b,2025-04-30T12:00:00+00:00,10\nc,2025-04-30T09:00:00+00:00,20\n")
    plan = _plan([_align("left", "right", tolerance=0)], [
        _field("key", "c01", "string"), _field("value", "right__c03", "integer", nullable=True),
    ], keys=["key"])
    bundle, answer = m2_run(plan, left, right)
    assert bundle.table_data["rows"] == [
        {"key": "a", "value": None}, {"key": "b", "value": None}, {"key": "c", "value": 20},
    ]
    replay = json.loads((bundle.published_dir / "replay.json").read_text(encoding="utf-8"))
    assert replay["step_audit"] == [{
        "step_id": "aligned", "op": "align", "mode": "asof_backward", "total_left_rows": 3,
        "matched_rows": 2, "unmatched_rows": 1, "match_coverage": "0.666666666667",
    }]
    assert "匹配 2/3，未匹配 1，覆盖率 0.666666666667" in answer.blocks[0].text


@pytest.mark.parametrize(("value", "column", "code"), [
    (1.0, "c02", "TYPE_ERROR"), ("1", "c02", "TYPE_ERROR"),
    (True, "c02", "TYPE_ERROR"), (1, "c09", "COLUMN_MISMATCH"),
    ("replacement", "c03", "TYPE_ERROR"),
])
def test_fillna_rejects_incompatible_and_unknown_columns(m2_run, tmp_path, value, column, code):
    path = _csv(tmp_path, "source", "key,amount,unknown\na,2,\nb,,\n")
    plan = _plan([_step("filled", "fillna", "source", fill=[{"column_id": column, "value": value}])],
                 [_field("key", "c01", "string")], keys=["key"])
    with pytest.raises(PlanValidationError) as exc:
        m2_run(plan, path)
    assert exc.value.code == code


def test_fillna_typed_values_and_difference_kinds(m2_run, tmp_path):
    path = _csv(tmp_path, "source", "id,integer,decimal,date,timestamp,boolean,text,base,filled_decimal\n"
                "a,8,2.25,2025-01-01,2025-01-01T12:00:00+00:00,true,alpha,1,0.75\n"
                "b,3,,,,,,1,\nc,,,,,,,1,\n")
    fill = dict(zip(["c02", "c04", "c05", "c06", "c07", "c09"], [
        10, "2025-02-01", "2025-02-01T01:00:00+01:00", False, "未知", 1.25,
    ], strict=True))
    plan = _plan([
        _step("filled", "fillna", "source", fill=[
            {"column_id": col, "value": value} for col, value in fill.items()
        ]),
        _step("differences", "metric", "filled", columns=["c01", "c04", "c05", "c06", "c07", "c09"], metrics=[
            {"name": "difference", "output": "mixed", "fields": ["c02", "c03"], "auxiliary_outputs": []},
            {"name": "difference", "output": "integer", "fields": ["c02", "c08"], "auxiliary_outputs": []},
        ]),
    ], [
        _field("id", "c01", "string"), _field("mixed", "mixed", "decimal", nullable=True),
        _field("integer", "integer", "integer"), _field("date", "c04", "string"),
        _field("timestamp", "c05", "string"), _field("boolean", "c06", "boolean"), _field("text", "c07", "string"),
        _field("filled_decimal", "c09", "decimal"),
    ], keys=["id"])
    bundle, _ = m2_run(plan, path)
    assert bundle.table_data["rows"] == [
        {"id": "a", "mixed": "5.75", "integer": 7, "date": "2025-01-01",
         "timestamp": "2025-01-01T12:00:00+00:00", "boolean": True, "text": "alpha", "filled_decimal": "0.75"},
        *[
            {"id": tag, "mixed": None, "integer": value, "date": "2025-02-01",
             "timestamp": "2025-02-01T01:00:00+01:00", "boolean": False, "text": "未知", "filled_decimal": "1.25"}
            for tag, value in [("b", 2), ("c", 9)]
        ],
    ]


def test_fillna_naive_timestamp_compares_with_aware_filters(m2_run, tmp_path):
    path = _csv(tmp_path, "source", "key,time\na,2025-01-01T09:00:00+00:00\nb,\nc,\n")
    plan = _plan([
        _step("filled", "fillna", "source", fill=[{"column_id": "c02", "value": "2025-01-01T12:00:00"}]),
        _step("filtered", "filter", "filled", filters=[
            _predicate("c02", "gte", "2025-01-01T13:00:00+01:00"),
            _predicate("c02", "in", ["2025-01-01T12:00:00+00:00"]),
        ]),
    ], [_field("key", "c01", "string")], keys=["key"])
    bundle, _ = m2_run(plan, path)
    assert bundle.table_data["rows"] == [{"key": "b"}, {"key": "c"}]


@pytest.mark.parametrize("semantic_count", [False, True])
def test_difference_rejects_incompatible_units_after_passthrough(m2_run, tmp_path, semantic_count):
    path = _csv(tmp_path, "source", "key,amount\na,10\nb,20\n")
    steps = [
        _step("totals", "aggregate", "source", group_by=[], aggregations=[
            _aggregation("amount", "sum", "c02"),
            _aggregation("other", "count" if semantic_count else "sum", None if semantic_count else "c02"),
        ]),
        _step("changes", "metric", "totals", columns=["amount", "other"], metrics=[
            {"name": "difference", "output": "delta", "fields": ["amount", "other"], "auxiliary_outputs": []},
        ]),
        _step("sorted", "sort", "changes", order_by=[{"column_id": "amount", "direction": "asc"}]),
        _step("published", "select", "sorted", columns=["amount", "other", "delta"]),
    ]
    fields = [_field("delta", "delta", "integer", unit="CNY")]
    if not semantic_count:
        fields.append(_field("other", "other", "integer", unit="count"))
    with pytest.raises(PlanValidationError, match="Difference operands and output must have compatible units") as exc:
        m2_run(_plan(steps, fields), path)
    assert exc.value.code == "TYPE_ERROR"


@pytest.mark.parametrize(("keep", "expected"), [("first", [2, 3]), ("last", [1, 5])])
@pytest.mark.parametrize("reverse_first", [False, True])
def test_deduplicate_nulls_last_stable_timestamp_ties_and_source_order(m2_run, tmp_path, keep, expected, reverse_first):
    path = _csv(tmp_path, "source", "key,time,id\n"
                "a,,1\nb,2025-01-01T00:00:00+00:00,2\n"
                "a,2025-01-01T01:00:00+01:00,3\na,2025-01-01T00:00:00+00:00,4\n"
                "b,2025-01-01T01:00:00+01:00,5\n")
    steps = [_step("reversed", "sort", "source", order_by=[{"column_id": "c03", "direction": "desc"}])] if reverse_first else []
    steps.append(_step("deduped", "deduplicate", "reversed" if reverse_first else "source", deduplicate={
        "keys": ["c01"], "order_by": [{"column_id": "c02", "direction": "asc"}], "keep": keep,
    }))
    bundle, _ = m2_run(_plan(steps, [_field("id", "c03", "integer")], keys=["id"]), path)
    assert [row["id"] for row in bundle.table_data["rows"]] == expected


def test_calendar_source_and_input_references_share_lifetime(m2_run, tmp_path):
    source = _csv(tmp_path, "source", "asset,date\na,2025-01-02\nb,\n")
    calendar = _csv(tmp_path, "calendar", "date\n2025-01-02\n\n2025-01-01\n2025-01-01\n")
    plan = _plan([
        _step("dates", "deduplicate", "calendar", deduplicate={
            "keys": ["c01"], "order_by": [{"column_id": "c01", "direction": "asc"}], "keep": "first",
        }),
        _step("missing", "calendar_diff", "source", group_by=["c01"], date_column="c02",
              calendar={"source_step": "dates", "date_column": "c01"}),
        _step("aligned", "align", "missing", "dates", alignment={
            "mode": "exact", "left_time": "c02", "right_time": "c01",
            "left_keys": [], "right_keys": [], "keep_unmatched": True,
            "tolerance_calendar_days": None, "period_end_override_id": None,
        }),
    ], [_field("asset", "c01", "string"), _field("date", "c02", "string"),
        _field("matched", "right__c01", "string")], keys=["asset", "date"])
    bundle, answer = m2_run(plan, source, calendar)
    assert bundle.table_data["rows"] == [
        {"asset": asset, "date": day, "matched": day}
        for asset, day in [("a", "2025-01-01"), ("b", "2025-01-01"), ("b", "2025-01-02")]
    ]
    assert "去重键为 c01" in answer.blocks[0].text
    assert "对齐模式为 exact" in answer.blocks[0].text


@pytest.mark.parametrize(("source_step", "code"), [
    ("missing", "SCHEMA_INVALID"), ("later", "SCHEMA_INVALID"), ("private", "POLICY_DENIED"),
])
def test_calendar_rejects_cycles_forward_and_unknown_sources(m2_run, tmp_path, source_step, code):
    path = _csv(tmp_path, "source", "asset,date\na,2025-01-02\n")
    plan = _plan([
        _step("missing", "calendar_diff", "source", group_by=["c01"], date_column="c02",
              calendar={"source_step": source_step, "date_column": "c02"}),
        _step("later", "select", "missing", columns=["c01", "c02"]),
    ], [_field("asset", "c01", "string")], keys=["asset"])
    with pytest.raises(PlanValidationError) as exc:
        m2_run(plan, path)
    assert exc.value.code == code


def test_dual_dataset_combined_cell_budget(m2_run, tmp_path):
    labels = ",".join(["key", "time", *(f"value{i}" for i in range(48))])
    record = ",".join(["1", "2025-01-01", *(["1"] * 48)])
    row_count = dsl_engine.MAX_CELLS // 100 + 1
    content = labels + "\n" + (record + "\n") * row_count
    left = _csv(tmp_path, "left", content)
    right = _csv(tmp_path, "right", content.replace("2025-01-01", "2025-01-02", 1))
    assert row_count * 50 <= dsl_engine.MAX_CELLS < row_count * 100
    plan = _plan([_align("left", "right", mode="exact")],
                 [_field("key", "c01", "integer")], keys=["key"])
    with pytest.raises(dsl_engine.DslLimitError, match="row or cell limit"):
        m2_run(plan, left, right)


@pytest.mark.parametrize("passthrough", ["direct", "select_sort", "metric"])
def test_published_aggregate_group_limit_through_row_preserving_steps(m2_run, tmp_path, passthrough):
    path = _csv(tmp_path, "source", "key\n" + "".join(f"{key}\n" for key in range(1001)))
    steps = [_step("grouped", "aggregate", "source", group_by=["c01"],
                   aggregations=[_aggregation("total", "count"), _aggregation("distinct", "count_distinct", "c01")])]
    if passthrough == "select_sort":
        steps.extend([
            _step("projected", "select", "grouped", columns=["c01", "total"]),
            _step("sorted", "sort", "projected", order_by=[{"column_id": "c01", "direction": "asc"}]),
        ])
    elif passthrough == "metric":
        steps.append(_step("changes", "metric", "grouped", columns=["c01"], metrics=[
            {"name": "difference", "output": "delta", "fields": ["total", "distinct"], "auxiliary_outputs": []},
        ]))
    plan = _plan(steps, [_field("key", "c01", "integer")], keys=["key"])
    with pytest.raises(dsl_engine.DslLimitError, match="1000 groups"):
        m2_run(plan, path)


def _spike_step(action):
    return _step("cleaned", "clean", "source", columns=["c03"], cleaning={
        "clean_rule": "calendar_neighbor_spike", "action": action,
        "calendar": {"source_step": "calendar", "date_column": "c01"},
        "date_column": "c02", "group_by": ["c01"], "multiplier": 1.30,
    })


@pytest.mark.parametrize("action", ["mark", "remove"])
def test_clean_spike_requires_both_actual_adjacent_calendar_observations(m2_run, tmp_path, action):
    days = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"]
    examples = {
        "spike": [None, "10", "13.000000000000000000000000001", "10", None],
        "boundary": [None, "10", "13", "10", None],
        "missing_previous": ["10", None, "30", "10", None],
        "missing_next": [None, "10", "30", None, "10"],
        "consecutive": ["10", "10", "30", "31", "10"],
        "downward": [None, "10", "-20", "10", None],
        "one_sided": [None, "10", "30", "25", None],
        "zero_neighbor": [None, "0", "30", "10", None],
        "negative_neighbor": [None, "-10", "20", "10", None],
        "weekend": [None, "10", None, "10", None],
    }
    observations = [
        (asset, day, value)
        for asset, values in examples.items()
        for day, value in zip(days, values)
        if value is not None
    ] + [("weekend", "2025-01-04", "30"), ("spike", "2025-01-02", "")]
    source = _csv(tmp_path, "source", "asset,date,nav\n" + "".join(
        f"{asset},{day},{value}\n" for asset, day, value in observations
    ))
    calendar = _csv(tmp_path, "calendar", "date\n" + "\n".join(days) + "\n")
    fields = [_field("asset", "c01", "string"), _field("date", "c02", "string")]
    if action == "mark":
        fields.append(_field("is_spike", "is_spike", "boolean"))
    bundle, _ = m2_run(_plan([_spike_step(action)], fields, keys=["asset", "date"]), source, calendar)
    spikes = [(asset, "2025-01-06") for asset in ("spike", "zero_neighbor", "negative_neighbor")]
    actual = bundle.table_data["rows"]
    expected_keys = [(asset, day) for asset, day, _ in observations if action == "mark" or (asset, day) not in spikes]
    assert [(row["asset"], row["date"]) for row in actual] == expected_keys
    if action == "mark":
        assert [(row["asset"], row["date"]) for row in actual if row["is_spike"]] == spikes


def test_fill_and_spike_removal_audit_in_replay_and_basis(m2_run, tmp_path):
    source = _csv(tmp_path, "source", "asset,date,value,quantity\n"
                  "a,2025-01-01,-10,1\na,2025-01-02,20,\na,2025-01-03,10,\nb,2025-01-02,,\n")
    calendar = _csv(tmp_path, "calendar", "date\n2025-01-01\n2025-01-02\n2025-01-03\n")
    cleaning = _spike_step("remove")
    cleaning["inputs"] = ["filled"]
    plan = _plan([
        _step("filled", "fillna", "source", fill=[
            {"column_id": "c03", "value": 10}, {"column_id": "c04", "value": 1},
        ]),
        cleaning,
    ], [_field("asset", "c01", "string"), _field("date", "c02", "string")], keys=["asset", "date"])
    bundle, answer = m2_run(plan, source, calendar)
    replay = json.loads((bundle.published_dir / "replay.json").read_text(encoding="utf-8"))
    assert replay["step_audit"] == [
        {"step_id": "filled", "op": "fillna", "affected_rows": 3, "per_column_filled": {"c03": 1, "c04": 3}},
        {"step_id": "cleaned", "op": "clean", "action": "remove", "removed_count": 1,
         "removed_row_keys": [{"c01": "a", "c02": "2025-01-02", "source_row": 1}]},
    ]
    assert "填补影响 3 行" in answer.blocks[0].text
    assert "剔除尖峰 1 行" in answer.blocks[0].text


def test_clean_rejects_duplicate_calendar_observations(m2_run, tmp_path):
    source = _csv(tmp_path, "source", "asset,date,nav\na,2025-01-02,10\na,2025-01-02,12\n")
    calendar = _csv(tmp_path, "calendar", "date\n2025-01-02\n")
    plan = _plan([_spike_step("mark")], [_field("asset", "c01", "string")], keys=["asset"])
    with pytest.raises(dsl_engine.DslExecutionError, match="Duplicate observations"):
        m2_run(plan, source, calendar)


def test_count_passthrough_still_audited_after_metric(m2_run, tmp_path, monkeypatch):
    source = _csv(tmp_path, "source", "id,amount\na,15\nb,17\n")
    plan = _plan([
        _step("counts", "aggregate", "source", group_by=[], aggregations=[
            _aggregation("total", "count"), _aggregation("positive", "count", filters=[_predicate("c02", "gt", 0)]),
        ]),
        _step("changes", "metric", "counts", columns=["total"], metrics=[
            {"name": "difference", "output": "positive", "fields": ["total", "positive"], "auxiliary_outputs": []},
        ]),
        _step("projected", "select", "changes", columns=["total", "positive"]),
    ], [_field("total", "total", "integer"), _field("difference", "positive", "integer")])

    write_json = dsl_engine._write_json

    def change_count_sample_size(path, data):
        if path.name == "result.json":
            data["output"]["fields"]["total"]["row_count"] += 1
            data["metrics"][0]["row_count"] += 1
        write_json(path, data)

    monkeypatch.setattr(dsl_engine, "_write_json", change_count_sample_size)
    with pytest.raises(VerificationError, match="Count metrics cannot be unavailable or disagree with row count") as exc:
        m2_run(plan, source)
    assert exc.value.code == "INVARIANT_VIOLATION"


@pytest.mark.parametrize("reachable", [False, True])
def test_basis_allows_only_one_reachable_dedup_including_calendar_branch(m2_run, tmp_path, reachable):
    source = _csv(tmp_path, "source", "asset,date\na,2025-01-02\n")
    calendar = _csv(tmp_path, "calendar", "date\n2025-01-01\n2025-01-02\n")
    daily = {"keys": ["c01"], "order_by": [{"column_id": "c01", "direction": "asc"}], "keep": "first"}
    plan = _plan([
        _step("daily", "deduplicate", "calendar", deduplicate=daily),
        _step("assets", "deduplicate", "source", deduplicate=daily),
        _step("missing", "calendar_diff", "assets", group_by=["c01"], date_column="c02",
              calendar={"source_step": "daily" if reachable else "calendar", "date_column": "c01"}),
    ], [_field("asset", "c01", "string"), _field("date", "c02", "string")], keys=["asset", "date"])
    if reachable:
        with pytest.raises(PlanValidationError, match="at most one reachable deduplication") as exc:
            m2_run(plan, source, calendar)
        assert exc.value.code == "SCHEMA_INVALID"
        return
    bundle, _ = m2_run(plan, source, calendar)
    assert bundle.manifest.basis_card.deduplication == plan.steps[1].options.deduplicate


def test_basis_preserves_warning_and_metadata_under_text_limit(m2_run, tmp_path):
    left = _csv(tmp_path, "left", "company,date\nC01,2024-04-04\n")
    columns = ["k" * 63 + str(index) for index in range(4)]
    steps = [
        _step("keys", "aggregate", "left", group_by=["c01", "c02"], aggregations=[
            _aggregation(column, "max", "c01") for column in columns
        ]),
        _step("deduped", "deduplicate", "keys", deduplicate={
            "keys": columns, "order_by": [{"column_id": column, "direction": "asc"} for column in columns],
            "keep": "first",
        }),
        _step("filtered", "filter", "deduped", filters=[
            _predicate("c01", "ne", "x" * 128) for _ in range(5)
        ]),
        _align("filtered", "corp_financials", right_time="c03", override="approved", columns=["c02"]),
        _step("grouped", "aggregate", "aligned", group_by=columns, aggregations=[_aggregation("total", "count")]),
    ]
    plan = _plan(steps, [_field("company", columns[0], "string")], keys=["company"])
    _, answer = m2_run(plan, left, FINANCIALS, authorized_period_end_overrides=frozenset({"approved"}))
    text = answer.blocks[0].text
    assert "完整条件见口径卡" in text
    assert "完整分组见复现清单" in text
    assert "去重键为" in text and "对齐模式为 asof_backward" in text
    assert text.endswith("。警告：look_ahead_override。")
