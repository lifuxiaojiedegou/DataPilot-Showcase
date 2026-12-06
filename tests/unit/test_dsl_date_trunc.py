"""Unit tests for Stage 2A: pure-stdlib DSL native date_trunc operation."""

from __future__ import annotations

import ast
import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from agent_app.dsl.validator import PlanValidationError, validate_plan
from agent_app.interactive.refinement import can_narrow_plan, narrow_plan
from agent_app.runtime_core.dsl_engine import execute_dsl_job
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.schemas import (
    AggregateItem,
    Context,
    Dataset,
    DateTrunc,
    Filter,
    MetricCall,
    Options,
    OutputSpec,
    PeriodShift,
    PlanOut,
    ProfileOut,
    ResultField,
    SortKey,
    Step,
)

REPO = Path(__file__).resolve().parents[2]


def _write_csv_dataset(tmp_path: Path, name: str, content: str) -> tuple[Dataset, ProfileOut, Path]:
    csv_path = tmp_path / f"{name}.csv"
    raw = content.encode("utf-8")
    csv_path.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    dataset = Dataset(id=name, sha256=digest, parser_profile_id="csv_utf8_v1", sheet=None)
    raw_profile = profile_csv_path(csv_path, dataset_id=name, profile_id="csv_utf8_v1")
    profile = ProfileOut.model_validate(raw_profile)
    return dataset, profile, csv_path


def _run_plan(tmp_path: Path, dataset: Dataset, profile: ProfileOut, csv_path: Path, plan: PlanOut) -> dict:
    ctx = Context(run_id="run_dt_test", datasets=[dataset], policy_id="m1", remaining_ms=30_000, plan_retry_count=0, heal_count=0)
    validated = validate_plan(plan, ctx=ctx, profiles={dataset.id: profile})
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    target = in_dir / f"{dataset.id}.csv"
    target.write_bytes(csv_path.read_bytes())
    ticket = {
        "mode": "dsl",
        "run_id": ctx.run_id,
        "datasets": [dataset.model_dump(mode="json")],
        "profiles": {dataset.id: profile.model_dump(mode="json")},
        "plan": validated.plan.model_dump(mode="json"),
        "plan_sha256": validated.plan_sha256,
        "basis_card": validated.basis_card.model_dump(mode="json"),
    }
    execute_dsl_job(ticket, in_dir, out_dir)
    result = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    if (out_dir / "table.json").exists():
        result["table"] = json.loads((out_dir / "table.json").read_text(encoding="utf-8"))
    return result


def test_runtime_core_remains_pure_stdlib():
    engine_path = REPO / "src" / "agent_app" / "runtime_core" / "dsl_engine.py"
    tree = ast.parse(engine_path.read_text(encoding="utf-8"))
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in stdlib, f"Non-stdlib import in dsl_engine.py: {root}"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            root = node.module.split(".")[0]
            assert root in stdlib, f"Non-stdlib import in dsl_engine.py: {root}"


@pytest.mark.parametrize(
    ("unit", "expected_rows"),
    [
        (
            "month",
            [
                {"bucket": "2025-12", "total": "100"},
                {"bucket": "2026-01", "total": "250"},
                {"bucket": "2026-04", "total": "400"},
            ],
        ),
        (
            "quarter",
            [
                {"bucket": "2025-Q4", "total": "100"},
                {"bucket": "2026-Q1", "total": "250"},
                {"bucket": "2026-Q2", "total": "400"},
            ],
        ),
        (
            "year",
            [
                {"bucket": "2025", "total": "100"},
                {"bucket": "2026", "total": "650"},
            ],
        ),
        (
            "week",
            [
                # 2025-12-29 belongs to ISO week 2026-W01!
                {"bucket": "2026-W01", "total": "350"},
                {"bucket": "2026-W15", "total": "400"},
            ],
        ),
    ],
)
def test_date_trunc_units_and_null_handling(tmp_path: Path, unit: str, expected_rows: list[dict]):
    csv_text = (
        "order_date,region,amount\n"
        "2025-12-29,华东,100\n"
        "2026-01-02,华东,250\n"
        "2026-04-10,华南,400\n"
        ",华北,50\n"
    )
    dataset, profile, csv_path = _write_csv_dataset(tmp_path, "sales", csv_text)
    plan = PlanOut(
        route="dsl",
        steps=[
            Step(
                id="s1",
                op="filter",
                inputs=["sales"],
                columns=[],
                options=Options(filters=[Filter(column_id="c01", operator="is_not_null", value=None)]),
            ),
            Step(
                id="s2",
                op="date_trunc",
                inputs=["s1"],
                columns=[],
                options=Options(date_trunc=DateTrunc(column_id="c01", unit=unit, output="bucket")),
            ),
            Step(
                id="s3",
                op="aggregate",
                inputs=["s2"],
                columns=[],
                options=Options(
                    group_by=["bucket"],
                    aggregations=[
                        AggregateItem(
                            output="total",
                            reducer="sum",
                            column="c03",
                            count_mode=None,
                            filters=[],
                            quantile=None,
                        ),
                    ],
                ),
            ),
            Step(
                id="s4",
                op="sort",
                inputs=["s3"],
                columns=[],
                options=Options(order_by=[SortKey(column_id="bucket", direction="asc")]),
            ),
        ],
        result=OutputSpec(
            kind="table",
            source="s4",
            fields=[
                ResultField(field="bucket", source_field="bucket", type="string", unit=None, nullable=True),
                ResultField(field="total", source_field="total", type="decimal", unit="CNY", nullable=True),
            ],
            key_columns=["bucket"],
            order_by=[SortKey(column_id="bucket", direction="asc")],
            chart=None,
        ),
        boundary=None,
    )
    res = _run_plan(tmp_path, dataset, profile, csv_path, plan)
    assert res["table"]["rows"] == expected_rows


def test_date_trunc_supports_timestamp_and_preserves_null_bucket(tmp_path: Path):
    csv_text = (
        "created_at,amount\n"
        "2026-02-14T09:30:00,120\n"
        "2026-02-28T23:59:59,80\n"
        ",40\n"
    )
    dataset, profile, csv_path = _write_csv_dataset(tmp_path, "events", csv_text)
    plan = PlanOut(
        route="dsl",
        steps=[
            Step(
                id="s1",
                op="date_trunc",
                inputs=["events"],
                columns=[],
                options=Options(date_trunc=DateTrunc(column_id="c01", unit="month", output="event_month")),
            ),
            Step(
                id="s2",
                op="aggregate",
                inputs=["s1"],
                columns=[],
                options=Options(
                    group_by=["event_month"],
                    aggregations=[
                        AggregateItem(
                            output="total",
                            reducer="sum",
                            column="c02",
                            count_mode=None,
                            filters=[],
                            quantile=None,
                        ),
                    ],
                ),
            ),
        ],
        result=OutputSpec(
            kind="table",
            source="s2",
            fields=[
                ResultField(field="event_month", source_field="event_month", type="string", unit=None, nullable=True),
                ResultField(field="total", source_field="total", type="decimal", unit=None, nullable=True),
            ],
            key_columns=["event_month"],
            order_by=[SortKey(column_id="event_month", direction="asc")],
            chart=None,
        ),
        boundary=None,
    )
    res = _run_plan(tmp_path, dataset, profile, csv_path, plan)
    rows = res["table"]["rows"]
    assert {"event_month": "2026-02", "total": "200"} in rows
    assert {"event_month": None, "total": "40"} in rows


def test_date_trunc_chains_with_period_shift_and_relative_change(tmp_path: Path):
    csv_text = (
        "order_date,amount\n"
        "2026-01-10,100\n"
        "2026-02-05,150\n"
        "2026-03-20,300\n"
    )
    dataset, profile, csv_path = _write_csv_dataset(tmp_path, "monthly", csv_text)
    plan = PlanOut(
        route="dsl",
        steps=[
            Step(
                id="s1",
                op="date_trunc",
                inputs=["monthly"],
                columns=[],
                options=Options(date_trunc=DateTrunc(column_id="c01", unit="month", output="order_month")),
            ),
            Step(
                id="s2",
                op="aggregate",
                inputs=["s1"],
                columns=[],
                options=Options(
                    group_by=["order_month"],
                    aggregations=[
                        AggregateItem(
                            output="rev",
                            reducer="sum",
                            column="c02",
                            count_mode=None,
                            filters=[],
                            quantile=None,
                        ),
                    ],
                ),
            ),
            Step(
                id="s3",
                op="period_shift",
                inputs=["s2"],
                columns=[],
                options=Options(
                    period_shift=PeriodShift(
                        period_column="order_month",
                        group_keys=[],
                        unit="month",
                        direction="previous",
                        offset=1,
                        columns=["rev"],
                        aliases=["prev_rev"],
                        keep_unmatched=True,
                    ),
                ),
            ),
            Step(
                id="s4",
                op="metric",
                inputs=["s3"],
                columns=["order_month", "rev", "prev_rev"],
                options=Options(
                    metrics=[
                        MetricCall(
                            output="mom_growth",
                            name="relative_change",
                            fields=["rev", "prev_rev"],
                            auxiliary_outputs=[],
                        ),
                    ],
                ),
            ),
        ],
        result=OutputSpec(
            kind="table",
            source="s4",
            fields=[
                ResultField(field="order_month", source_field="order_month", type="string", unit=None, nullable=False),
                ResultField(field="rev", source_field="rev", type="decimal", unit="CNY", nullable=False),
                ResultField(field="mom_growth", source_field="mom_growth", type="decimal", unit=None, nullable=True),
            ],
            key_columns=["order_month"],
            order_by=[SortKey(column_id="order_month", direction="asc")],
            chart=None,
        ),
        boundary=None,
    )
    res = _run_plan(tmp_path, dataset, profile, csv_path, plan)
    rows = res["table"]["rows"]
    assert rows[0]["order_month"] == "2026-01" and rows[0]["mom_growth"] is None
    assert rows[1]["order_month"] == "2026-02" and rows[1]["mom_growth"] == "0.5"
    assert rows[2]["order_month"] == "2026-03" and rows[2]["mom_growth"] == "1"


def test_date_trunc_validation_rejects_non_date_and_duplicate_output(tmp_path: Path):
    csv_text = "order_date,region,amount\n2026-01-01,华东,100\n"
    dataset, profile, _ = _write_csv_dataset(tmp_path, "sales", csv_text)
    ctx = Context(run_id="run_bad_dt", datasets=[dataset], policy_id="m1", remaining_ms=30_000, plan_retry_count=0, heal_count=0)

    bad_type = PlanOut(
        route="dsl",
        steps=[
            Step(
                id="s1",
                op="date_trunc",
                inputs=["sales"],
                columns=[],
                options=Options(date_trunc=DateTrunc(column_id="c02", unit="month", output="m")),
            ),
        ],
        result=OutputSpec(
            kind="table",
            source="s1",
            fields=[ResultField(field="m", source_field="m", type="string", unit=None, nullable=True)],
            key_columns=["m"],
            order_by=[],
            chart=None,
        ),
        boundary=None,
    )
    with pytest.raises(PlanValidationError) as exc_info:
        validate_plan(bad_type, ctx=ctx, profiles={dataset.id: profile})
    assert exc_info.value.code == "TYPE_ERROR"

    duplicate_out = PlanOut(
        route="dsl",
        steps=[
            Step(
                id="s1",
                op="date_trunc",
                inputs=["sales"],
                columns=[],
                options=Options(date_trunc=DateTrunc(column_id="c01", unit="month", output="c02")),
            ),
        ],
        result=OutputSpec(
            kind="table",
            source="s1",
            fields=[ResultField(field="c02", source_field="c02", type="string", unit=None, nullable=True)],
            key_columns=["c02"],
            order_by=[],
            chart=None,
        ),
        boundary=None,
    )
    with pytest.raises(PlanValidationError) as exc_dup:
        validate_plan(duplicate_out, ctx=ctx, profiles={dataset.id: profile})
    assert exc_dup.value.code == "COLUMN_MISMATCH"


def test_followup_refinement_supports_date_trunc_pipeline():
    plan = PlanOut(
        route="dsl",
        steps=[
            Step(
                id="s1",
                op="date_trunc",
                inputs=["sales"],
                columns=[],
                options=Options(date_trunc=DateTrunc(column_id="c01", unit="month", output="order_month")),
            ),
            Step(
                id="s2",
                op="aggregate",
                inputs=["s1"],
                columns=[],
                options=Options(
                    group_by=["order_month"],
                    aggregations=[
                        AggregateItem(
                            output="rev",
                            reducer="sum",
                            column="c03",
                            count_mode=None,
                            filters=[],
                            quantile=None,
                        ),
                    ],
                ),
            ),
            Step(
                id="s3",
                op="sort",
                inputs=["s2"],
                columns=[],
                options=Options(order_by=[SortKey(column_id="order_month", direction="asc")]),
            ),
        ],
        result=OutputSpec(
            kind="table",
            source="s3",
            fields=[
                ResultField(field="order_month", source_field="order_month", type="string", unit=None, nullable=True),
                ResultField(field="rev", source_field="rev", type="decimal", unit="CNY", nullable=True),
            ],
            key_columns=["order_month"],
            order_by=[SortKey(column_id="order_month", direction="asc")],
            chart=None,
        ),
        boundary=None,
    )
    assert can_narrow_plan(plan, "sales") is True
    narrowed = narrow_plan(plan, "sales", Filter(column_id="c02", operator="eq", value="华东"))
    assert narrowed.steps[0].op == "filter"
    assert narrowed.steps[1].op == "date_trunc"
    assert narrowed.steps[1].inputs == [narrowed.steps[0].id]
