import json
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path

import pytest

from agent_app.dsl.validator import validate_plan
from agent_app.planner.fixtures import L1FixturePlanner
from agent_app.runtime_core import dsl_engine
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.schemas import Context, Dataset, PlanIn, PlanOut, ProfileOut, ResultManifest


BENCHMARK = Path(__file__).resolve().parents[2] / "benchmark"


def _read_json(path):
    return json.loads(path.read_bytes())


def _plan_context(csv_path):
    dataset_id = csv_path.stem
    context = Context(
        run_id="test_run", policy_id="m1", remaining_ms=20_000, plan_retry_count=0, heal_count=0,
        datasets=[Dataset(
            id=dataset_id, sha256=sha256(csv_path.read_bytes()).hexdigest(),
            sheet=None, parser_profile_id="csv_utf8_v1",
        )],
    )
    profile = ProfileOut.model_validate(profile_csv_path(csv_path, dataset_id=dataset_id, profile_id="test_profile"))
    return context, profile


def _execute(plan, context, profile, in_dir, out_dir):
    validated = validate_plan(plan, ctx=context, profiles={profile.dataset_id: profile})
    ticket = {
        "mode": "dsl_run", "run_id": context.run_id,
        "datasets": [dataset.model_dump(mode="json") for dataset in context.datasets],
        "profiles": {profile.dataset_id: profile.model_dump(mode="json")},
        "plan": plan.model_dump(mode="json"), "plan_sha256": validated.plan_sha256,
        "basis_card": validated.basis_card.model_dump(mode="json"),
    }
    dsl_engine.execute_dsl_job(ticket, in_dir, out_dir)
    candidate = _read_json(out_dir / "result.json")
    result = candidate.pop("output")
    assert candidate.pop("step_audit") == []
    return result, ResultManifest.model_validate(candidate)


@pytest.mark.parametrize("task_id", [f"L1-{number:02d}" for number in range(1, 7)])
def test_l1_engine_matches_csv_expectations(task_id, tmp_path, monkeypatch, public_benchmark_tasks, l1_csv_expectations):
    rendered = []

    def capture_render(plot_data, image_path):
        rendered.append(plot_data)
        image_path.write_bytes(b"rendered in the live Docker integration test")

    # Matplotlib and the CJK font are installed in the sandbox image.
    monkeypatch.setattr(dsl_engine, "render_bar_chart", capture_render)
    expected = l1_csv_expectations[task_id]
    task = public_benchmark_tasks[task_id]
    csv_path = BENCHMARK / "data" / task["datasets"][0]
    context, profile = _plan_context(csv_path)
    plan = L1FixturePlanner().propose_plan(PlanIn(
        ctx=context, question=task["question"], available_columns=profile.columns, catalog_id="l1",
    ))

    result, manifest = _execute(plan, context, profile, csv_path.parent, tmp_path)

    assert (result["kind"], result["status"]) == (expected["kind"], expected["status"])
    if result["kind"] == "scalar":
        assert set(result["fields"]) == set(expected["fields"])
        assert [metric.metric_id for metric in manifest.metrics] == list(result["fields"])
        for field, wanted in expected["fields"].items():
            actual = result["fields"][field]
            metric = next(metric for metric in manifest.metrics if metric.metric_id == field)
            assert actual["unit"] == wanted["unit"]
            assert actual["row_count"] == metric.row_count
            assert metric.unit == wanted["unit"].lower()
            assert metric.currency == (wanted["unit"] if wanted["unit"] == "CNY" else None)
            if field == "average_amount_cny":
                assert type(actual["value"]) is float
                assert actual["value"] == pytest.approx(wanted["value"], abs=1e-4, rel=0)
                assert float(Decimal(metric.canonical_value)) == actual["value"]
                assert metric.row_count == result["fields"]["row_count"]["value"]
            else:
                assert type(actual["value"]) is int
                assert actual["value"] == wanted["value"]
                assert metric.canonical_value == str(wanted["value"])
    elif result["kind"] == "table":
        table = _read_json(tmp_path / "table.json")
        assert table["columns"] == expected["columns"]
        assert table["key_columns"] == expected["key_columns"]
        assert table["units"] == {name: spec["unit"] for name, spec in expected["columns"].items() if "unit" in spec}
        assert table["total_rows"] == result["total_rows"] == len(expected["rows"]) == len(table["rows"])
        assert table["truncated"] is False
        for actual, wanted in zip(table["rows"], expected["rows"], strict=True):
            assert actual.keys() == wanted.keys()
            for name, value in wanted.items():
                if table["columns"][name]["type"] == "decimal":
                    assert type(actual[name]) is str
                    assert Decimal(actual[name]) == Decimal(value)
                    if name == "nav":
                        assert actual[name] == value
                else:
                    assert type(actual[name]) is type(value)
                    assert actual[name] == value
    else:
        plot_data = _read_json(tmp_path / "plot-data.json")
        assert rendered == [plot_data]
        assert plot_data == expected["chart"]
        assert result["point_count"] == len(plot_data["points"])
        assert manifest.charts[0].source_table_id == manifest.tables[0].id
        assert manifest.tables[0].sha256 == sha256((tmp_path / "plot-data.json").read_bytes()).hexdigest()


def _step(step_id, op, source, *, columns=(), **options):
    return {"id": step_id, "op": op, "inputs": [source], "columns": list(columns), "options": options}


def _result_field(name, column, kind, *, nullable=False):
    return {"field": name, "source_field": column, "type": kind, "unit": None, "nullable": nullable}


def _plan(steps, fields, *, kind="scalar", key_columns=(), order_by=(), chart=None):
    return PlanOut.model_validate({
        "route": "dsl", "steps": steps, "boundary": None,
        "result": {
            "kind": kind, "source": steps[-1]["id"], "fields": fields,
            "key_columns": list(key_columns), "order_by": list(order_by), "chart": chart,
        },
    })


def _aggregation(name, reducer, column=None, *, count_mode=None, filters=()):
    return {
        "output": name, "reducer": reducer, "column": column, "count_mode": count_mode,
        "filters": list(filters), "quantile": None,
    }


def test_not_equal_excludes_nulls_and_preserves_exact_nonblank_text(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(b"label,val\nx,1\n,2\n x ,3\n ,4\n")
    context, profile = _plan_context(csv_path)
    plan = _plan(
        [_step("s1", "filter", "sample", filters=[{"column_id": "c01", "operator": "ne", "value": "x"}])],
        [_result_field("label", "c01", "string"), _result_field("value", "c02", "integer")],
        kind="table", key_columns=["label"],
    )

    _execute(plan, context, profile, tmp_path, tmp_path)

    assert _read_json(tmp_path / "table.json")["rows"] == [{"label": " x ", "value": 3}]


def test_group_by_preserves_leading_zero_store_ids(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(
        b"store_id,amount,zero,signed_zero,fraction,decimal_zero\n"
        b"00123,100,0,-0,0.50,0.00\n"
        b"123,200,0,+0,-0.25,0.00\n"
    )
    context, profile = _plan_context(csv_path)
    assert [column.kind for column in profile.columns] == [
        "text", "integer", "integer", "integer", "decimal", "decimal",
    ]
    plan = _plan(
        [_step("s1", "aggregate", "sample", group_by=["c01"],
               aggregations=[_aggregation("total", "sum", "c02")])],
        [_result_field("store_id", "c01", "string"), _result_field("total", "total", "integer")],
        kind="table", key_columns=["store_id"],
    )

    _execute(plan, context, profile, tmp_path, tmp_path)

    assert _read_json(tmp_path / "table.json")["rows"] == [
        {"store_id": "00123", "total": 100}, {"store_id": "123", "total": 200},
    ]


def test_empty_group_retains_zero_count_and_null_mean(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(b"label,val\nx,1.00\n")
    context, profile = _plan_context(csv_path)
    plan = _plan(
        [
            _step("s1", "filter", "sample", filters=[{"column_id": "c01", "operator": "eq", "value": "other"}]),
            _step("s2", "aggregate", "s1", group_by=[], aggregations=[
                _aggregation("row_count", "count", count_mode="rows"), _aggregation("mean", "mean", "c02"),
            ]),
        ],
        [_result_field("row_count", "row_count", "integer"), _result_field("mean", "mean", "number", nullable=True)],
    )

    result, manifest = _execute(plan, context, profile, tmp_path, tmp_path)

    assert result["fields"] == {
        "row_count": {"value": 0, "unit": None, "row_count": 0},
        "mean": {"value": None, "unit": None, "row_count": 0},
    }
    count, mean = manifest.metrics
    assert (count.canonical_value, count.status, count.row_count) == ("0", "ok", 0)
    assert (mean.canonical_value, mean.status, mean.reason_code, mean.row_count) == (None, "unavailable", "no_valid_rows", 0)


def test_exact_sum_uses_only_its_own_filtered_rows_and_decimal_context(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(b"label,amount\na,123456789012345678901234567890.01\na,0.02\nb,99\n")
    context, profile = _plan_context(csv_path)
    plan = _plan(
        [_step("s1", "aggregate", "sample", group_by=[], aggregations=[
            _aggregation("row_count", "count", count_mode="rows"),
            _aggregation("total", "sum", "c02", filters=[{"column_id": "c01", "operator": "eq", "value": "a"}]),
        ])],
        [_result_field("row_count", "row_count", "integer"), _result_field("total", "total", "decimal")],
    )

    with localcontext(prec=6):
        result, manifest = _execute(plan, context, profile, tmp_path, tmp_path)

    assert result["fields"]["row_count"]["value"] == 3
    assert result["fields"]["total"]["value"] == "123456789012345678901234567890.03"
    assert manifest.metrics[1].row_count == 2


def test_aggregate_refuses_more_than_one_thousand_groups(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(("group\n" + "".join(f"{index}\n" for index in range(1001))).encode())
    context, profile = _plan_context(csv_path)
    plan = _plan(
        [_step("s1", "aggregate", "sample", group_by=["c01"], aggregations=[
            _aggregation("row_count", "count", count_mode="rows"),
        ])],
        [_result_field("group", "c01", "integer"), _result_field("row_count", "row_count", "integer")],
        kind="table", key_columns=["group"],
    )

    with pytest.raises(dsl_engine.DslLimitError, match="1000 groups"):
        _execute(plan, context, profile, tmp_path, tmp_path)


def test_engine_rejects_a_reordered_header_with_the_same_width(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(b"id,amount\n1,2\n")
    context, profile = _plan_context(csv_path)
    plan = _plan(
        [_step("s1", "select", "sample", columns=["c01"])],
        [_result_field("id", "c01", "integer")], kind="table", key_columns=["id"],
    )
    csv_path.write_bytes(b"amount,id\n2,1\n")

    with pytest.raises(dsl_engine.DslExecutionError, match="CSV header does not match the frozen profile"):
        _execute(plan, context, profile, tmp_path, tmp_path)


def test_engine_tolerates_profile_parse_errors_and_short_rows(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(
        b'" id\t number ",quantity,amount,date,timestamp,note\n'
        b"1,5,1.25,2026-01-01,2026-01-01T00:00:00,text\n"
        b"2,NaN,-Inf,2026-02-30,2026-01-01T25:00:00,Inf\n"
        b"3\n"
    )
    context, profile = _plan_context(csv_path)
    plan = _plan(
        [_step("s1", "select", "sample", columns=["c01", "c06"])],
        [_result_field("id", "c01", "integer"), _result_field("note", "c06", "string", nullable=True)],
        kind="table", key_columns=["id"],
    )

    _execute(plan, context, profile, tmp_path, tmp_path)

    assert _read_json(tmp_path / "table.json")["rows"] == [
        {"id": 1, "note": "text"}, {"id": 2, "note": None}, {"id": 3, "note": None},
    ]


def test_table_output_order_is_stable_and_nulls_last_without_sort_step(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("id,rank,label\n1,,乙\n2,2,中\n3,2,中\n4,2,乙\n5,1,中\n6,,中\n", encoding="utf-8")
    context, profile = _plan_context(csv_path)
    plan = _plan(
        [_step("s1", "select", "sample", columns=["c01", "c02", "c03"])],
        [_result_field("id", "c01", "integer"), _result_field("rank", "c02", "integer", nullable=True),
         _result_field("label", "c03", "string")],
        kind="table", key_columns=["id"],
        order_by=[{"column_id": "rank", "direction": "desc"}, {"column_id": "label", "direction": "asc"}],
    )

    _execute(plan, context, profile, tmp_path, tmp_path)

    assert [row["id"] for row in _read_json(tmp_path / "table.json")["rows"]] == [2, 3, 4, 5, 6, 1]


def test_chart_output_order_uses_timestamp_offsets_without_sort_step(tmp_path, monkeypatch):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(b"time,value\n2026-01-01T08:30:00+08:00,2\n2026-01-01T00:00:00,1\n")
    context, profile = _plan_context(csv_path)
    monkeypatch.setattr(dsl_engine, "render_bar_chart", lambda plot, path: path.write_bytes(b"chart"))
    plan = _plan(
        [_step("s1", "select", "sample", columns=["c01", "c02"])],
        [_result_field("time", "c01", "string"), _result_field("value", "c02", "integer")],
        kind="chart", order_by=[{"column_id": "time", "direction": "asc"}],
        chart={"kind": "bar", "step_id": "s1", "x": "c01", "y": "c02"},
    )

    _execute(plan, context, profile, tmp_path, tmp_path)

    assert [point["value"] for point in _read_json(tmp_path / "plot-data.json")["points"]] == [1, 2]


def test_tiny_nonzero_mean_preserves_its_value_and_plain_format(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(b"amount\n0.0000000000000\n0.0000000000020\n")
    context, profile = _plan_context(csv_path)
    plan = _plan(
        [_step("s1", "aggregate", "sample", group_by=[], aggregations=[_aggregation("mean", "mean", "c01")])],
        [_result_field("mean", "mean", "decimal")],
    )

    result, manifest = _execute(plan, context, profile, tmp_path, tmp_path)

    assert result["fields"]["mean"]["value"] == manifest.metrics[0].canonical_value == "0.000000000001"


def test_timestamp_reductions_compare_utc_instants(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(
        b"time\n2026-01-01T00:00:00\n2026-01-01T00:00:00+00:00\n2025-12-31T20:00:00-05:00\n"
    )
    context, profile = _plan_context(csv_path)
    plan = _plan(
        [_step("s1", "aggregate", "sample", group_by=[], aggregations=[
            _aggregation("distinct", "count_distinct", "c01"),
            _aggregation("oldest", "min", "c01"),
            _aggregation("latest", "max", "c01"),
        ])],
        [_result_field("distinct", "distinct", "integer"), _result_field("oldest", "oldest", "string"),
         _result_field("latest", "latest", "string")],
    )

    result, _ = _execute(plan, context, profile, tmp_path, tmp_path)

    assert {name: field["value"] for name, field in result["fields"].items()} == {
        "distinct": 2, "oldest": "2026-01-01T00:00:00", "latest": "2025-12-31T20:00:00-05:00",
    }


@pytest.mark.parametrize("operator", ["aggregate", "deduplicate"])
def test_timestamp_group_keys_and_filter_use_utc_instants(tmp_path, operator):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes(
        b"time,value\n2026-01-01T00:00:00,1\n2026-01-01T08:00:00+08:00,2\n2026-01-01T00:01:00+00:00,3\n"
    )
    context, profile = _plan_context(csv_path)
    steps = [_step("selected", "filter", "sample", filters=[
        {"column_id": "c01", "operator": "in", "value": ["2026-01-01T00:00:00+00:00"]},
    ])]
    if operator == "aggregate":
        steps.append(_step("s2", operator, "selected", group_by=["c01"],
                           aggregations=[_aggregation("total", "sum", "c02")]))
        source, expected = "total", 3
    else:
        steps.append(_step("s2", operator, "selected", deduplicate={
            "keys": ["c01"], "order_by": [{"column_id": "c02", "direction": "desc"}], "keep": "first",
        }))
        source, expected = "c02", 2
    plan = _plan(
        steps, [_result_field("time", "c01", "string"), _result_field("value", source, "integer")],
        kind="table", key_columns=["time"],
    )

    _execute(plan, context, profile, tmp_path, tmp_path)

    assert [row["value"] for row in _read_json(tmp_path / "table.json")["rows"]] == [expected]
