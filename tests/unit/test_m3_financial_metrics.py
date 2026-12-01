import json
import math
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_app.budget import offline_model_metadata
from agent_app.dsl.validator import PlanValidationError, validate_plan
from agent_app.eval_adapter import build_attempt_from_bundle, extract_extra_claims
from agent_app.graph.m1_graph import run_m1_graph
from agent_app.runtime_core import dsl_engine
from agent_app.runtime_core.metrics import DSL_ENGINE_VERSION, METRIC_REGISTRY, list_financial_metrics
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox.collector import collect_outputs
from agent_app.sandbox.dsl_runner import DslRunOutcome
from agent_app.schemas import Context, PlanOut, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv
from agent_app.synthesize.templates import synthesize_answer
from agent_app.verify.verifier import VerificationError, verify_and_publish
from test_graph_and_eval_adapter import local_runner


DATA = Path(__file__).resolve().parents[2] / "benchmark" / "data"
ANNUAL = {"frequency": "daily", "periods_per_year": 252}
SPAN_FIELDS = ("trading_day_intervals", "missing_trading_days", "removed_spike_rows")


def _step(id_, op, *inputs, columns=(), **options):
    return {"id": id_, "op": op, "inputs": list(inputs), "columns": list(columns), "options": options}


def _field(name, kind="decimal", *, source=None, unit=None, nullable=False):
    return {"field": name, "source_field": source or name, "type": kind, "unit": unit, "nullable": nullable}


def _ratio(name, *, nullable=False):
    return _field(name, "number", unit="ratio", nullable=nullable)


def _count(name):
    return _field(name, "integer", unit="count")


def _plan(steps, fields, *, keys=()):
    return PlanOut.model_validate({"route": "dsl", "steps": steps, "boundary": None, "result": {
        "kind": "table" if keys else "scalar", "source": steps[-1]["id"], "fields": fields,
        "key_columns": list(keys), "order_by": [{"column_id": key, "direction": "asc"} for key in keys],
        "chart": None,
    }})


def _call(name, fields, aux=(), *, output=None, **options):
    return {"name": name, "output": output or name, "fields": list(fields), "auxiliary_outputs": list(aux), **options}


def _metric(input_, *calls, id_="metric", columns=(), **options):
    return _step(id_, "metric", input_, columns=columns, metrics=list(calls), **options)


def _calendar(source="data", *, date_column="c01"):
    return {"calendar": {"source_step": source, "date_column": date_column}, "date_column": date_column}


def _filter(input_, value, *, id_="selected", column="c02"):
    return _step(id_, "filter", input_, filters=[{
        "column_id": column, "operator": "in" if isinstance(value, list) else "eq", "value": value,
    }])


def _clean(input_, calendar, *, price="c03"):
    return _step("cleaned", "clean", input_, columns=[price], cleaning={
        "clean_rule": "calendar_neighbor_spike", "action": "remove",
        "group_by": ["c02"], "multiplier": 1.30, **_calendar(calendar),
    })


def _shift(input_, unit="quarter", *, id_="shifted", offset=1, period="c02", groups=("c01",),
           columns=("c03",), aliases=("previous",), keep=True):
    return _step(id_, "period_shift", input_, period_shift={
        "period_column": period, "group_keys": list(groups), "unit": unit, "direction": "previous",
        "offset": offset, "columns": list(columns), "aliases": list(aliases), "keep_unmatched": keep,
    })


def _align(left, right, columns, *, mode="exact", time="c01", right_time="c01", keys=()):
    return _step("aligned", "align", left, right, columns=columns, alignment={
        "mode": mode, "left_time": time, "right_time": right_time,
        "left_keys": list(keys), "right_keys": list(keys), "keep_unmatched": False,
        "tolerance_calendar_days": 31 if mode == "asof_backward" else None, "period_end_override_id": None,
    })


def _single_row(input_, **columns):
    return _step("single", "aggregate", input_, group_by=[], aggregations=[{
        "output": output, "reducer": "max", "column": column, "count_mode": None, "filters": [], "quantile": None,
    } for output, column in columns.items()])


@pytest.fixture
def m3_run(tmp_path):
    def run(plan, data, *, validate_only=False, extra_data=None, edit_candidate=None,
            allow_explicit_zero_risk_free=False):
        input_dir, output_dir = tmp_path / "in", tmp_path / "out"
        input_dir.mkdir()
        output_dir.mkdir()
        store = RunStore(tmp_path / "runs.sqlite")
        store.init_db()
        records, profiles = [], {}
        for input_data, fallback in [(data, "data"), (extra_data, "extra")]:
            if input_data is None:
                continue
            if isinstance(input_data, Path):
                path = input_data
            else:
                path = tmp_path / f"{fallback}.csv"
                path.write_text(input_data, encoding="utf-8")
            dataset_id = path.stem
            record = ingest_csv(path, store, tmp_path / "snapshots", session_id="session", dataset_id=dataset_id)
            records.append(record)
            shutil.copyfile(record.stored_path, input_dir / path.name)
            profiles[dataset_id] = ProfileOut.model_validate(
                profile_csv_path(input_dir / path.name, dataset_id=dataset_id, profile_id=f"profile_{dataset_id}")
            )
        context = Context(
            run_id="run_m3", policy_id="m3", datasets=[record.dataset for record in records],
            remaining_ms=100_000, plan_retry_count=0, heal_count=0,
        )
        validated = validate_plan(
            plan, ctx=context, profiles=profiles, allow_explicit_zero_risk_free=allow_explicit_zero_risk_free,
        )
        if validate_only:
            return validated
        store.create_run(context.run_id, session_id="session")
        dsl_engine.execute_dsl_job({
            "mode": "dsl_run", "run_id": context.run_id, "plan": plan.model_dump(mode="json"),
            "plan_sha256": validated.plan_sha256, "basis_card": validated.basis_card.model_dump(mode="json"),
            "datasets": [dataset.model_dump(mode="json") for dataset in context.datasets],
            "profiles": {key: profile.model_dump(mode="json") for key, profile in profiles.items()},
        }, input_dir, output_dir)
        if edit_candidate is not None:
            candidate_path = output_dir / "result.json"
            candidate = json.loads(candidate_path.read_bytes())
            edit_candidate(candidate)
            candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
        outcome = DslRunOutcome(
            context.run_id, "sha256:" + "b" * 64, collect_outputs(output_dir, tmp_path),
            20.0, 5.0, 10.0, 2.0, 3.0, plan_sha256=validated.plan_sha256,
            dataset_identities=tuple((record.dataset, record.version) for record in records),
        )
        return verify_and_publish(
            outcome, validated=validated, dataset_records=records, published_root=tmp_path / "published", store=store,
        )

    return run


def _values(bundle):
    return {key: item["value"] for key, item in bundle.scalar_fields.items()}


def _reason(bundle, metric):
    return next(fact.reason_code for fact in bundle.manifest.metrics if fact.metric_id == metric)


def test_metric_registry_is_versioned_and_json_serializable():
    row = {"difference", "relative_change", "roe", "current_ratio", "debt_asset_ratio", "net_margin", "period_return"}
    series = {"cumulative_return", "annualized_return", "max_drawdown", "sharpe", "annual_volatility",
              "pearson_correlation"}
    assert set(METRIC_REGISTRY) == row | series
    assert DSL_ENGINE_VERSION == dsl_engine.DSL_ENGINE_VERSION == "dsl_m3_v1"
    metadata = json.loads(json.dumps(list_financial_metrics()))
    assert list_financial_metrics() == list_financial_metrics()
    assert {item["name"]: item["mode"] for item in metadata} == {
        **dict.fromkeys(row, "row"), **dict.fromkeys(series, "series"),
    }
    assert all(item["function_version"] == DSL_ENGINE_VERSION for item in metadata)
    assert METRIC_REGISTRY["max_drawdown"].aux_kinds == ("date", "date")
    assert METRIC_REGISTRY["sharpe"].requires_risk_free
    assert "nonpositive_equity" in METRIC_REGISTRY["roe"].failure_reasons


@pytest.mark.parametrize(("unit", "periods", "kind"), [
    ("quarter", ["2024-Q4", "2025Q1", "2025Q3"], "string"),
    ("month", ["2024-12", "2025-01", "2025-03"], "string"),
    ("year", ["2024", "2025", "2027"], "integer"),
    ("quarter", ["2024-12-31", "2025-03-01", "2025-07-01"], "string"),
    ("month", ["2024-12-31", "2025-01-30", "2025-03-01"], "string"),
    ("year", ["2024-11-01", "2025-01-01", "2027-01-01"], "string"),
])
@pytest.mark.parametrize("keep", [True, False])
def test_period_shift_uses_exact_offsets_and_preserves_group_boundaries(m3_run, unit, periods, kind, keep):
    older, newer, gap = periods
    plan = _plan([_shift("data", unit, keep=keep)], [
        _field("row_id", "integer", source="c03"), _field("period", kind, source="c02", nullable=True),
        _field("previous", "integer", nullable=True),
    ], keys=["row_id"])
    bundle = m3_run(plan, f"group,period,value\nA,{gap},30\nA,{older},10\nA,{newer},20\nB,{newer},40\n,{newer},50\nA,,60\n")
    assert {row["row_id"]: row["previous"] for row in bundle.table_data["rows"]} == (
        {10: None, 20: 10, 30: None, 40: None, 50: None, 60: None} if keep else {20: 10}
    )


@pytest.mark.parametrize("period", ["2025Q2", "2025-q2", "2025Q5"])
def test_period_shift_rejects_duplicate_or_malformed_periods(m3_run, period):
    plan = _plan([_shift("data")], [_field("row_id", "integer", source="c03"),
                                   _field("previous", "integer", nullable=True)], keys=["row_id"])
    with pytest.raises(dsl_engine.DslExecutionError):
        m3_run(plan, f"group,period,value\nA,2025-Q2,10\nA,{period},20\n")


@pytest.mark.parametrize("options", [
    {"unit": "month", "period": "c03"}, {"groups": ("c02",)},
    {"columns": ("absent",)}, {"aliases": ("c01",)},
    {"columns": ("c01", "c03"), "aliases": ("previous", "previous")},
])
def test_validator_rejects_incompatible_period_shift_schema(m3_run, options):
    plan = _plan([_shift("data", **options)], [_field("previous", "integer", nullable=True)])
    with pytest.raises(PlanValidationError):
        m3_run(plan, "group,period,value\nA,2025Q2,10\n", validate_only=True)


def test_validator_rejects_duplicate_period_shift_groups(m3_run):
    plan = _plan([_shift("data")], [_field("previous", "integer", nullable=True)])
    plan.steps[0].options.period_shift.group_keys.append("c01")
    with pytest.raises(PlanValidationError, match="group keys must be distinct"):
        m3_run(plan, "group,period,value\nA,2025Q2,10\n", validate_only=True)


@pytest.mark.parametrize("right_time", ["c03", "c04", "previous"])
def test_period_shift_preserves_financial_alignment_provenance(m3_run, right_time):
    right = _shift("corp_financials", columns=["c04"])
    step = _align("data", "shifted", ["c02"], mode="asof_backward", time="c02", right_time=right_time,
                  keys=["c01"])
    plan = _plan([right, step], [_field("quarter", "string", source="right__c02")], keys=["quarter"])
    data = "company_id,date\nC01,2025-12-31\n"
    if right_time == "c04":
        m3_run(plan, data, extra_data=DATA / "corp_financials.csv", validate_only=True)
    else:
        with pytest.raises(PlanValidationError, match="must use published_at"):
            m3_run(plan, data, extra_data=DATA / "corp_financials.csv", validate_only=True)


SPIKES = """date,asset,price
2025-01-01,A,1
2025-01-02,A,5
2025-01-03,A,1
2025-01-05,A,2
2025-01-01,B,1
2025-01-02,B,1
2025-01-03,B,5
2025-01-04,B,1
2025-01-05,B,1
"""


@pytest.mark.parametrize("filter_first", [True, False])
def test_return_span_counts_distinguish_original_missing_and_removed_rows(m3_run, filter_first):
    if filter_first:
        steps = [_filter("data", "A"), _clean("selected", "data")]
    else:
        steps = [_clean("data", "data"), _filter("cleaned", "A")]
    steps.extend([
        _step("projected", "select", steps[-1]["id"], columns=["c01", "c03"]),
        _step("ordered", "sort", "projected", order_by=[{"column_id": "c01", "direction": "desc"}]),
        _step("calendar", "select", "data", columns=["c01"]),
        _metric("ordered", _call("cumulative_return", ["c03"], SPAN_FIELDS),
                _call("annualized_return", ["c03"], frequency="daily", periods_per_year=6), **_calendar("calendar")),
    ])
    fields = [_field("cumulative_return"), _field("annualized_return"), *(_count(name) for name in SPAN_FIELDS)]
    bundle = m3_run(_plan(steps, fields), SPIKES)
    values = _values(bundle)
    assert Decimal(values["cumulative_return"]) == 1
    assert abs(Decimal(values["annualized_return"]) - Decimal("1.828427124746190097603377448")) < Decimal("1e-26")
    assert tuple(values[name] for name in SPAN_FIELDS) == (4, 1, 1)
    assert bundle.manifest.basis_card.annualization_k == 6


@pytest.mark.parametrize(("prices", "reason", "intervals", "missing"), [
    (["1", "0", "2"], "nonpositive_price", 2, 0),
    (["1", "", ""], "insufficient_samples", 0, 2),
    (["1", "2", "3"], "insufficient_samples", 0, 3),
])
def test_span_metrics_emit_unavailable_and_counts_for_invalid_or_empty_series(m3_run, prices, reason, intervals, missing):
    source = "data" if missing != 3 else "selected"
    steps = [] if source == "data" else [_filter("data", 0, column="c02")]
    steps.append(_metric(source, _call("cumulative_return", ["c02"], SPAN_FIELDS),
                         _call("annualized_return", ["c02"], **ANNUAL), **_calendar()))
    fields = [_field(name, nullable=True) for name in ("cumulative_return", "annualized_return")]
    plan = _plan(steps, [*fields, *(_count(name) for name in SPAN_FIELDS)])
    bundle = m3_run(plan, "date,price\n" + "".join(f"2025-01-0{i},{p}\n" for i, p in enumerate(prices, 1)))
    for field in fields:
        assert _values(bundle)[field["field"]] is None
        assert _reason(bundle, field["field"]) == reason
    assert tuple(_values(bundle)[name] for name in SPAN_FIELDS) == (intervals, missing, 0)


@pytest.mark.parametrize(("prices", "drawdown", "peak", "trough", "reason"), [
    (["10", "10", "5", "20", "10"], "0.5", 1, 3, None),
    (["1", "0.5", "0.49999999999999999999999999999999999"], "0.5", 1, 3, None),
    (["1", "2", "3"], "0", 1, 1, None),
    (["1", "-2", "3"], None, None, None, "nonpositive_price"),
])
def test_max_drawdown_uses_exact_ties_and_publishes_date_evidence(m3_run, prices, drawdown, peak, trough, reason):
    fields = [_field("max_drawdown", nullable=True), *(
        _field(name, "string", nullable=True) for name in ("peak_date", "trough_date")
    )]
    step = _metric("data", _call("max_drawdown", ["c02"], ["peak_date", "trough_date"]), date_column="c01")
    data = "date,price\n" + "".join(f"2025-01-0{i},{p}\n" for i, p in reversed(list(enumerate(prices, 1))))
    bundle = m3_run(_plan([step], fields), data)
    expected_dates = {name: f"2025-01-0{day}" if day else None
                      for name, day in [("peak_date", peak), ("trough_date", trough)]}
    values = _values(bundle)
    assert (None if values["max_drawdown"] is None else Decimal(values["max_drawdown"])) == (
        Decimal(drawdown) if drawdown is not None else None
    )
    assert _reason(bundle, "max_drawdown") == reason
    assert {key: values[key] for key in expected_dates} == expected_dates
    assert {fact.metric_id for fact in bundle.manifest.metrics} == {"max_drawdown"}
    assert bundle.replay_manifest["scalar_fields"] == bundle.scalar_fields
    answer = synthesize_answer(bundle)
    assert {(ref.artifact_id, ref.entry_id) for block in answer.blocks[1:] for ref in block.evidence} == {
        (bundle.published.result_id, "max_drawdown"),
        (bundle.published.replay_id, "peak_date"), (bundle.published.replay_id, "trough_date"),
    }
    for value in expected_dates.values():
        if value is not None:
            assert any(value in block.text for block in answer.blocks[1:])
    bundle.scalar_fields["peak_date"]["value"] = "2000-01-01"
    bundle.replay_manifest.clear()
    assert synthesize_answer(bundle) == answer


def test_text_and_boolean_scalars_use_verified_replay_evidence(m3_run, tmp_path):
    plan = _plan([_single_row("data", label="c01", active="c02")],
                 [_field("label", "string"), _field("active", "boolean")])
    bundle = m3_run(plan, "label,active\n报告 2025 Q2,true\n")
    answer = synthesize_answer(bundle)
    result = build_attempt_from_bundle(bundle, task_id="scalar_fields", submission_dir=tmp_path)["result"]
    assert _values(bundle) == {"label": "报告 2025 Q2", "active": True}
    assert bundle.manifest.metrics == []
    assert result["fields"] == {"label": {"value": "报告 2025 Q2"}, "active": {"value": True}}
    assert {ref.artifact_id for block in answer.blocks[1:] for ref in block.evidence} == {bundle.published.replay_id}
    assert extract_extra_claims(answer, result, bundle) == []


@pytest.mark.parametrize("tampered_date", ["20250101", "2025-02-29"])
def test_verifier_rejects_noncanonical_or_impossible_scalar_dates(m3_run, tampered_date):
    step = _metric("data", _call("max_drawdown", ["c02"], ["peak_date", "trough_date"]), date_column="c01")
    plan = _plan([step], [_field("peak_date", "string")])

    def replace_date(candidate):
        candidate["output"]["fields"]["peak_date"]["value"] = tampered_date

    with pytest.raises(VerificationError, match="scalar date is invalid"):
        m3_run(plan, "date,price\n2025-01-01,2\n2025-01-02,1\n", edit_candidate=replace_date)


def _risk_free(method="explicit_zero", column=None, *, source_id=None):
    return {"method": method, "column": column, "source_id": source_id}


@pytest.mark.parametrize(("method", "rate"), [
    ("already_periodic", "0.01"), ("annual_simple", "0.02"),
    ("annual_compound", "0.0201"), ("explicit_zero", "0.0"),
])
def test_sharpe_and_volatility_use_adjacent_returns_and_convert_risk_free(m3_run, method, rate):
    risk_free = _risk_free(method, None if method == "explicit_zero" else "c03")
    annual = {"frequency": "daily", "periods_per_year": 2}
    step = _metric("data", _call("sharpe", ["c02"], ["return_days", "return_coverage"],
                                 risk_free=risk_free, **annual),
                   _call("annual_volatility", ["c02"], **annual), **_calendar())
    fields = [_field("sharpe"), _count("return_days"), _field("return_coverage"), _field("annual_volatility")]
    bundle = m3_run(_plan([step], fields), (
        "date,price,rf\n"
        f"2025-01-01,100,1\n2025-01-02,110,{rate}\n2025-01-03,,1\n"
        f"2025-01-04,120,1\n2025-01-05,144,{rate}\n"
    ), allow_explicit_zero_risk_free=method == "explicit_zero")
    actual = _values(bundle)
    assert actual["return_days"] == 2
    assert Decimal(actual["return_coverage"]) == Decimal("0.5")
    assert float(actual["sharpe"]) == pytest.approx(3 if method == "explicit_zero" else 2.8)
    assert float(actual["annual_volatility"]) == pytest.approx(0.1)
    warnings = ["explicit_zero_risk_free"] if method == "explicit_zero" else []
    assert bundle.manifest.basis_card.warning_codes == warnings
    assert bundle.manifest.basis_card.annualization_k == 2
    assert ("explicit_zero_risk_free" in synthesize_answer(bundle).blocks[0].text) == bool(warnings)


@pytest.mark.parametrize(("prices", "rates", "method", "reason", "days"), [
    (["1", "2", "3"], ["0", "-1", "0"], "annual_compound", "invalid_risk_free", None),
    (["1", "2", "3"], ["0", "-1.1", "0"], "annual_compound", "invalid_risk_free", None),
    (["1", "2", "3"], ["0", "", "0"], "already_periodic", "insufficient_samples", 1),
    (["1", "", "3"], ["0", "0", "0"], "explicit_zero", "insufficient_samples", 0),
    (["1", "1", "1.000000000001"], ["0", "0", "0"], "explicit_zero", "zero_volatility", 2),
    (["1", "2", "-3"], ["0", "0", "0"], "explicit_zero", "nonpositive_price", None),
])
def test_sharpe_returns_audited_failure_reasons(m3_run, prices, rates, method, reason, days):
    step = _metric("data", _call("sharpe", ["c02"], ["return_days", "return_coverage"],
                                 risk_free=_risk_free(method, None if method == "explicit_zero" else "c03"),
                                 **ANNUAL), **_calendar())
    plan = _plan([step], [_field("sharpe", nullable=True), _field("return_days", "integer", nullable=True),
                          _field("return_coverage", nullable=True)])
    csv = "date,price,rf\n" + "".join(f"2025-01-0{i},{p},{rf}\n"
                                     for i, (p, rf) in enumerate(zip(prices, rates), 1))
    bundle = m3_run(plan, csv, allow_explicit_zero_risk_free=method == "explicit_zero")
    actual = _values(bundle)
    assert actual["sharpe"] is None
    assert _reason(bundle, "sharpe") == reason
    if days is not None:
        assert actual["return_days"] == days
        assert Decimal(actual["return_coverage"]) == Decimal(days) / 2


def test_volatility_requires_two_valid_returns(m3_run):
    step = _metric("data", _call("annual_volatility", ["c02"], ["return_days", "return_coverage"], **ANNUAL),
                   **_calendar())
    fields = [_field("annual_volatility", nullable=True), _count("return_days"), _field("return_coverage")]
    bundle = m3_run(_plan([step], fields), "date,price\n2025-01-01,100\n2025-01-02,110\n2025-01-03,\n")
    assert _reason(bundle, "annual_volatility") == "insufficient_samples"
    assert _values(bundle) == {"annual_volatility": None, "return_days": 1, "return_coverage": "0.5"}


@pytest.mark.parametrize(("income", "opening", "closing", "average", "value", "reason"), [
    ("3", "2", "3", "2.5", "1.2", None),
    ("3", "-4", "4", "0", None, "zero_denominator"),
    ("3", "-2", "4", "1", None, "nonpositive_equity"),
    ("3", "-2", "-3", "-2.5", None, "nonpositive_equity"),
    ("", "2", "3", "2.5", None, "missing_input"),
    ("3", "", "3", None, None, "missing_input"),
])
def test_roe_always_emits_exact_average_equity_when_available(m3_run, income, opening, closing, average, value, reason):
    single = _single_row("selected", income="c02", opening="c03", closing="c04")
    metric = _metric("single", _call("roe", ["income", "opening", "closing"], ["average_equity"]))
    plan = _plan([_filter("data", "A", column="c01"), single, metric],
                 [_field("roe", nullable=True), _field("average_equity", nullable=True)])
    bundle = m3_run(plan, f"company,income,open,close\nA,{income},{opening},{closing}\nB,1,2,3\n")
    assert _values(bundle) == {"roe": value, "average_equity": average}
    assert _reason(bundle, "roe") == reason


@pytest.mark.parametrize(("base", "reason", "value"), [
    ("3", None, "0.6666666666666666666666666667"), ("0", "nonpositive_base", None),
    ("-2", "nonpositive_base", None), ("", "missing_input", None),
])
def test_relative_change_consumes_exact_shifted_base(m3_run, base, reason, value):
    steps = [_shift("data"), _filter("shifted", "2025Q1"), _single_row("selected", current="c03", base="previous"),
             _metric("single", _call("relative_change", ["current", "base"]))]
    bundle = m3_run(_plan(steps, [_field("relative_change", nullable=True)]),
                    f"company,quarter,revenue\nA,2024Q4,{base}\nA,2025Q1,5\n")
    assert _values(bundle) == {"relative_change": value}
    assert _reason(bundle, "relative_change") == reason


@pytest.mark.parametrize("metric", ["difference", "relative_change"])
def test_unit_mismatch_rejects_incompatible_operands(m3_run, metric):
    steps = [_shift("data"), _metric("shifted", _call(metric, ["c03", "previous"]), columns=["c03", "previous"])]
    fields = [_field("current", "integer", source="c03", unit="CNY"),
              _field("previous", "integer", unit="USD", nullable=True)]
    with pytest.raises(PlanValidationError) as error:
        m3_run(_plan(steps, fields, keys=["current"]), "company,quarter,value\nA,2024Q4,2\nA,2025Q1,3\n",
               validate_only=True)
    assert error.value.code == "TYPE_ERROR"


@pytest.mark.parametrize(("denominator", "value", "reason"), [
    ("4", "0.75", None), ("0", None, "zero_denominator"), ("-4", None, "nonpositive_denominator"),
])
def test_audited_ratio_metrics_validate_denominators(m3_run, denominator, value, reason):
    metrics = ("current_ratio", "debt_asset_ratio", "net_margin")
    steps = [_single_row("data", numerator="c01", denominator="c02"),
             _metric("single", *(_call(name, ["numerator", "denominator"]) for name in metrics))]
    bundle = m3_run(_plan(steps, [_field(name, nullable=True) for name in metrics]), f"num,den\n3,{denominator}\n")
    assert _values(bundle) == dict.fromkeys(metrics, value)
    assert {_reason(bundle, name) for name in metrics} == {reason}


def _present(input_, column, id_):
    return _step(id_, "filter", input_, filters=[{"column_id": column, "operator": "is_not_null", "value": None}])


def _paired_returns(left, right, left_price, right_price, calendar):
    return [
        _metric(left, _call("period_return", [left_price], output="asset_return"),
                id_="left_returns", columns=["c01"], **_calendar(calendar)),
        _metric(right, _call("period_return", [right_price], output="benchmark_return"),
                id_="right_returns", columns=["c01"], **_calendar(calendar)),
        _present("left_returns", "asset_return", "left_valid"),
        _present("right_returns", "benchmark_return", "right_valid"),
        _align("left_valid", "right_valid", ["benchmark_return"]),
        _metric("aligned", _call("pearson_correlation", ["asset_return", "right__benchmark_return"],
                                 ["paired_days"], output="pearson_r")),
    ]


def test_period_return_drops_both_sides_of_gaps_and_align_pairs_on_end_date(m3_run):
    a = [100, 110, 500, 100, 120, None, 200, 220, 264]
    b = [100, 110, 500, None, 400, 500, 200, 220, 264]
    data = "date,asset,price\n" + "".join(
        f"2025-01-0{i},{asset},{price}\n" for asset, prices in [("A", a), ("B", b)]
        for i, price in enumerate(prices, 1) if price is not None
    )
    steps = [_filter("data", "A"), _clean("selected", "data"), _filter("data", "B", id_="benchmark")]
    steps.extend(_paired_returns("cleaned", "benchmark", "c03", "c03", "data"))
    bundle = m3_run(_plan(steps, [_field("pearson_r"), _count("paired_days")]), data)
    actual = _values(bundle)
    assert actual["paired_days"] == 3
    assert Decimal(actual["pearson_r"]) == 1


@pytest.mark.parametrize(("csv", "reason", "pairs"), [
    ("1,2\n1,3\n", "zero_variance", 2),
    ("1,2\n1.000000000001,3\n", "zero_variance", 2),
    ("1,2\n,3\n4,\n", "insufficient_samples", 1),
])
def test_pearson_rejects_insufficient_or_constant_pairs(m3_run, csv, reason, pairs):
    step = _metric("data", _call("pearson_correlation", ["c01", "c02"], ["paired_days"]))
    bundle = m3_run(_plan([step], [_field("pearson_correlation", nullable=True), _count("paired_days")]), "x,y\n" + csv)
    assert _values(bundle) == {"pearson_correlation": None, "paired_days": pairs}
    assert _reason(bundle, "pearson_correlation") == reason


@pytest.mark.parametrize("name", ["period_return", "cumulative_return", "max_drawdown"])
@pytest.mark.parametrize("bad_date", ["duplicate", "outside"])
def test_calendar_metrics_reject_duplicate_and_off_calendar_observation_dates(m3_run, name, bad_date):
    step = _metric("data", _call(name, ["c02"]), **_calendar("extra"),
                   columns=["c01"] if name == "period_return" else [])
    fields = [_field(name, nullable=True)]
    if name == "period_return":
        fields.append(_field("date", "string", source="c01"))
    plan = _plan([step], fields, keys=["date"] if name == "period_return" else [])
    date_ = "2025-01-01" if bad_date == "duplicate" else "2025-01-03"
    with pytest.raises(dsl_engine.DslExecutionError):
        m3_run(plan, f"date,price\n2025-01-01,1\n{date_},2\n",
               extra_data="date\n2025-01-01\n2025-01-02\n")


@pytest.mark.parametrize(("calls", "options", "columns", "error_code"), [
    ([_call("sum", ["c03"])], {}, [], "POLICY_DENIED"),
    ([_call("difference", ["c03", "c04"]), _call("pearson_correlation", ["c03", "c04"])], {}, [], "SCHEMA_INVALID"),
    ([_call("cumulative_return", ["c03"])], {"date_column": "c01"}, [], "SCHEMA_INVALID"),
    ([_call("max_drawdown", ["c03"], ["peak_date"])], _calendar(), [], "SCHEMA_INVALID"),
    ([_call("max_drawdown", ["c03"], ["max_drawdown", "trough_date"])], _calendar(), [], "COLUMN_MISMATCH"),
    ([_call("max_drawdown", ["c03"])], _calendar(), ["c02"], "SCHEMA_INVALID"),
    ([_call("max_drawdown", ["c03"])], {**_calendar(), "group_by": ["c03"]}, [], "SCHEMA_INVALID"),
    ([_call("max_drawdown", ["c02"])], _calendar(), [], "TYPE_ERROR"),
    ([_call("sharpe", ["c03"], risk_free=_risk_free("explicit_zero", "c04"), **ANNUAL)], _calendar(), [], "SCHEMA_INVALID"),
    ([_call("sharpe", ["c03"], risk_free=_risk_free("already_periodic", "c02"), **ANNUAL)], _calendar(), [], "TYPE_ERROR"),
    ([_call("sharpe", ["c03"], risk_free=_risk_free("annual_simple"), **ANNUAL)], _calendar(), [], "SCHEMA_INVALID"),
])
def test_validator_enforces_metric_registry_contract(m3_run, calls, options, columns, error_code):
    plan = _plan([_metric("data", *calls, columns=columns, **options)], [_field(calls[0]["output"])])
    with pytest.raises(PlanValidationError) as error:
        m3_run(plan, "date,asset,price,rf\n2025-01-01,A,1,0\n", validate_only=True)
    assert error.value.code == error_code


def test_validator_rejects_conflicting_annualization_factors(m3_run):
    step = _metric("data", _call("annualized_return", ["c02"], **ANNUAL),
                   _call("annual_volatility", ["c02"], frequency="weekly", periods_per_year=52), **_calendar())
    with pytest.raises(PlanValidationError) as error:
        m3_run(_plan([step], [_field("annualized_return"), _field("annual_volatility")]),
               "date,price\n2025-01-01,1\n", validate_only=True)
    assert error.value.code == "SCHEMA_INVALID"


def test_grouped_series_emit_one_summary_per_asset(m3_run):
    metric = _metric("data", _call("cumulative_return", ["c03"], SPAN_FIELDS), group_by=["c02"], **_calendar())
    fields = [_field("asset", "string", source="c02"), _ratio("cumulative_return", nullable=True),
              *(_count(item) for item in SPAN_FIELDS)]
    data = "date,asset,price\n2025-01-01,A,1\n2025-01-03,A,2\n2025-01-02,B,3\n"
    bundle = m3_run(_plan([metric], fields, keys=["asset"]), data)
    assert bundle.table_data["rows"] == [
        {"asset": "A", "cumulative_return": 1.0, **dict(zip(SPAN_FIELDS, (2, 1, 0)))},
        {"asset": "B", "cumulative_return": None, **dict(zip(SPAN_FIELDS, (0, 2, 0)))},
    ]


def test_scalar_canonical_decimal_fits_rfc_and_matches_numeric_projection(m3_run):
    step = _metric("single", _call("net_margin", ["numerator", "denominator"], output="margin"),
                   _call("current_ratio", ["denominator", "small"], output="tiny"))
    plan = _plan([_single_row("data", numerator="c01", denominator="c02", small="c03"), step],
                 [_ratio("margin"), _ratio("tiny")])
    bundle = m3_run(plan, "n,d,k\n-1e-80,1,1e80\n")
    for fact in bundle.manifest.metrics:
        canonical = fact.canonical_value
        assert len(canonical) <= 64
        assert canonical != "-0" and "e" not in canonical.lower()
        assert _values(bundle)[fact.metric_id] == float(canonical)


FILINGS = (
    "company_id,quarter,period_end,published_at,net_income,equity\n"
    "A,2025Q1,2025-03-31,2025-08-01,10,80\n"
    "A,2025Q2,2025-06-30,2025-07-10,20,120\n"
)


@pytest.mark.parametrize("project_before_shift", [False, True])
def test_period_shift_blocks_unpublished_equity(m3_run, project_before_shift):
    steps = []
    source, extra_data = "extra", FILINGS
    data = "company_id,as_of\nA,2025-07-15\n"
    if project_before_shift:
        data, extra_data = FILINGS, None
        steps.append(_step("projected", "select", "data", columns=["c01", "c02", "c05", "c06"]))
        source = "projected"
    steps.append(_shift(source, columns=["c06"], aliases=["opening_equity"]))
    if project_before_shift:
        steps.append(_filter("shifted", "2025Q2"))
    steps.append(_metric(
        steps[-1]["id"], _call("roe", ["c05", "opening_equity", "c06"]),
        columns=["c01"] if project_before_shift else ["c01", "c04"],
    ))
    roe_source = "roe"
    if not project_before_shift:
        steps.append(_align("data", "metric", ["roe"], mode="asof_backward", time="c02", right_time="c04",
                            keys=["c01"]))
        roe_source = "right__roe"
    plan = _plan(steps, [
        _field("company_id", "string", source="c01"), _field("roe", "number", source=roe_source, nullable=True),
    ], keys=["company_id"])

    bundle = m3_run(plan, data, extra_data=extra_data)

    assert bundle.table_data["rows"] == [{"company_id": "A", "roe": None}]
    diagnostics = next(entry for entry in bundle.replay_manifest["step_audit"] if entry["op"] == "metric_diagnostics")
    assert [item["reason_code"] for item in diagnostics["unavailable_cells"]] == ["unpublished_prior_period"]


@pytest.mark.parametrize(("last_prior_filing", "last_prior_currency", "expected", "reason"), [
    ("2025-07-10T10:00:00", "USD", None, "unpublished_prior_period"),
    ("", "USD", None, "unpublished_prior_period"),
    ("2025-07-10T08:00:00", "CNY", None, "currency_mismatch"),
    ("2025-07-10T08:00:00", "", None, "currency_mismatch"),
    ("2025-07-10T08:00:00", "USD", 30, None),
])
def test_aggregated_filings_enforce_disclosure_and_currency_on_period_shift(
    m3_run, last_prior_filing, last_prior_currency, expected, reason,
):
    steps = [
        _step("grouped", "aggregate", "data", group_by=["c01", "c02"], aggregations=[{
            "output": "revenue", "reducer": "sum", "column": "c04", "filters": [],
            "count_mode": None, "quantile": None,
        }]),
        _shift("grouped", columns=["revenue"]),
        _filter("shifted", "2025-06-30"),
    ]
    plan = _plan(steps, [
        _field("company_id", "string", source="c01"), _field("previous", "integer", nullable=True),
    ], keys=["company_id"])
    data = (
        "company_id,period_end,published_at,revenue,currency\n"
        "A,2025-03-31,2025-07-10T11:00:00+02:00,10,USD\n"
        f"A,2025-03-31,{last_prior_filing},20,{last_prior_currency}\n"
        "A,2025-06-30,2025-07-10T09:30:00+00:00,40,USD\n"
    )

    bundle = m3_run(plan, data)

    assert bundle.table_data["rows"] == [{"company_id": "A", "previous": expected}]
    diagnostics = next((
        entry["unavailable_cells"] for entry in bundle.replay_manifest["step_audit"]
        if entry["op"] == "metric_diagnostics"
    ), [])
    assert [item["reason_code"] for item in diagnostics] == ([reason] if reason else [])


def test_alignment_preserves_right_filing_disclosure_for_period_shift(m3_run):
    steps = [
        _align("data", "extra", ["c01", "c02", "c04"], mode="asof_backward",
               time="c02", right_time="c03", keys=["c01"]),
        _shift("aligned", period="right__c02", groups=["right__c01"], columns=["right__c04"]),
        _filter("shifted", "2025-06-30", column="right__c02"),
    ]
    plan = _plan(steps, [
        _field("company_id", "string", source="right__c01"), _field("previous", "integer", nullable=True),
    ], keys=["company_id"])
    data = "ticker,as_of\nA,2025-07-25\nA,2025-07-15\n"
    filings = (
        "company_id,period_end,published_at,revenue\n"
        "A,2025-03-31,2025-07-20,10\n"
        "A,2025-06-30,2025-07-10,20\n"
    )

    bundle = m3_run(plan, data, extra_data=filings)

    assert bundle.table_data["rows"] == [{"company_id": "A", "previous": None}]
    diagnostics = next(entry for entry in bundle.replay_manifest["step_audit"] if entry["op"] == "metric_diagnostics")
    assert [item["reason_code"] for item in diagnostics["unavailable_cells"]] == ["unpublished_prior_period"]


@pytest.mark.parametrize("column", ["c03", "c04"])
def test_fillna_rejects_disclosure_or_period_dates_by_frozen_origin(m3_run, column):
    plan = _plan([
        _single_row("data", source_date=column),
        _step("filled", "fillna", "single", fill=[{"column_id": "source_date", "value": "2025-01-01"}]),
    ], [_field("source_date", "string")], keys=["source_date"])

    with pytest.raises(PlanValidationError, match="Cannot fill missing disclosure or period dates") as error:
        m3_run(plan, FILINGS, validate_only=True)

    assert error.value.code == "POLICY_DENIED"


def test_fillna_clears_trusted_company_origin_before_period_shift(m3_run):
    plan = _plan([
        _step("filled", "fillna", "data", fill=[{"column_id": "c01", "value": "A"}]),
        _shift("filled", columns=["c06"]),
    ], [_field("quarter", "string", source="c02"), _field("previous", "integer", nullable=True)], keys=["quarter"])

    with pytest.raises(PlanValidationError, match="period_shift requires company_id grouping") as error:
        m3_run(plan, FILINGS, validate_only=True)

    assert error.value.code == "POLICY_DENIED"


@pytest.mark.parametrize("drop_company", [False, True])
def test_period_shift_requires_company_grouping(m3_run, drop_company):
    steps = [_step("projected", "select", "data", columns=["c02", "c03"])] if drop_company else []
    steps.append(_shift("projected" if drop_company else "data", groups=[]))
    plan = _plan(steps, [_field("quarter", "string", source="c02"), _field("previous", "integer", nullable=True)],
                 keys=["quarter"])
    data = "company_id,quarter,revenue\nA,2025Q3,100\nB,2025Q4,200\n"

    with pytest.raises(PlanValidationError, match="company_id") as error:
        m3_run(plan, data, validate_only=True)

    assert error.value.code in {"POLICY_DENIED", "SCHEMA_INVALID"}


def test_period_shift_rejects_cross_currency_relative_change(m3_run):
    steps = [
        _step("projected", "select", "data", columns=["c01", "c02", "c03"]),
        _shift("projected"),
        _filter("shifted", "2025Q4"),
        _metric("selected", _call("relative_change", ["c03", "previous"]), columns=["c01"]),
    ]
    plan = _plan(steps, [_field("company_id", "string", source="c01"), _ratio("relative_change", nullable=True)],
                 keys=["company_id"])
    data = "company_id,quarter,revenue,currency\nA,2025Q3,100,CNY\nA,2025Q4,200,USD\n"

    bundle = m3_run(plan, data)

    assert bundle.table_data["rows"] == [{"company_id": "A", "relative_change": None}]
    diagnostics = next(entry for entry in bundle.replay_manifest["step_audit"] if entry["op"] == "metric_diagnostics")
    assert [item["reason_code"] for item in diagnostics["unavailable_cells"]] == ["currency_mismatch"]


def test_validator_rejects_roe_with_incompatible_equity_units(m3_run):
    steps = [
        _shift("data", columns=["c04"], aliases=["opening_equity"]),
        _metric("shifted", _call("roe", ["c03", "opening_equity", "c04"], ["average_equity"]),
                columns=["c01", "opening_equity", "c04"]),
    ]
    plan = _plan(steps, [
        _field("company_id", "string", source="c01"), _ratio("roe", nullable=True),
        _field("opening_equity", "integer", unit="USD", nullable=True),
        _field("closing_equity", "integer", source="c04", unit="CNY"),
        _field("average_equity", unit="CNY", nullable=True),
    ], keys=["company_id"])

    with pytest.raises(PlanValidationError) as error:
        m3_run(plan, "company_id,quarter,income,equity\nA,2025Q3,10,80\nA,2025Q4,20,120\n", validate_only=True)

    assert error.value.code == "TYPE_ERROR"


@pytest.mark.parametrize("approved", [False, True])
def test_sharpe_explicit_zero_requires_authorization(local_runner, tmp_path, approved):
    options, _, _ = local_runner
    path = tmp_path / "prices.csv"
    path.write_text("date,price\n2025-01-01,100\n2025-01-02,110\n2025-01-03,132\n", encoding="utf-8")
    record = ingest_csv(path, options["store"], options["inputs_root"], session_id="test", dataset_id="prices")
    profile = ProfileOut.model_validate(profile_csv_path(record.stored_path, dataset_id="prices", profile_id="profile"))
    step = _metric("prices", _call("sharpe", ["c02"], risk_free=_risk_free(), **ANNUAL), **_calendar("prices"))
    plan = _plan([step], [_ratio("sharpe")])
    planner = Mock(model_metadata=offline_model_metadata)
    planner.propose_plan.return_value = plan
    authorization = {"allow_explicit_zero_risk_free": True} if approved else {}

    outcome = run_m1_graph(
        **options, session_id="test", question="Calculate Sharpe", planner=planner, dataset_records=[record],
        max_plan_retries=0, **authorization,
    )
    context = planner.propose_plan.call_args.args[0].ctx

    if approved:
        validated = validate_plan(plan, ctx=context, profiles={"prices": profile}, **authorization)
        assert validated.basis_card.warning_codes == ["explicit_zero_risk_free"]
        assert outcome.status == "completed"
        assert outcome.dsl_run_count == 1
        assert _values(outcome.bundle)["sharpe"] > 0
    else:
        with pytest.raises(PlanValidationError) as error:
            validate_plan(plan, ctx=context, profiles={"prices": profile})
        assert error.value.code == outcome.failure.code == "POLICY_DENIED"
        assert outcome.dsl_run_count == 0


@pytest.mark.parametrize(("method", "column", "source_id", "code"), [
    ("explicit_zero", None, "data", "SCHEMA_INVALID"),
    ("already_periodic", "c03", "unregistered_curve", "POLICY_DENIED"),
])
def test_sharpe_rejects_invalid_risk_free_source_id(m3_run, method, column, source_id, code):
    risk_free = _risk_free(method, column, source_id=source_id)
    step = _metric("data", _call("sharpe", ["c02"], risk_free=risk_free, **ANNUAL), **_calendar())

    with pytest.raises(PlanValidationError) as error:
        m3_run(_plan([step], [_ratio("sharpe")]), "date,price,rf\n2025-01-01,100,0\n",
               validate_only=True, allow_explicit_zero_risk_free=True)

    assert error.value.code == code


def test_return_span_counts_missing_days_between_valid_endpoints(m3_run):
    step = _metric("data", _call("cumulative_return", ["c02"], SPAN_FIELDS), **_calendar())
    fields = [_ratio("cumulative_return"), *(_count(name) for name in SPAN_FIELDS)]
    data = "date,price\n2025-01-01,\n2025-01-02,100\n2025-01-03,\n2025-01-04,110\n2025-01-05,\n"

    values = _values(m3_run(_plan([step], fields), data))

    assert tuple(values[name] for name in SPAN_FIELDS) == (2, 1, 0)


def test_fillna_preserves_removed_spikes_for_return_span(m3_run):
    steps = [
        _clean("data", "data"),
        _step("filled", "fillna", "cleaned", fill=[{"column_id": "c04", "value": "unknown"}]),
        _metric("filled", _call("cumulative_return", ["c03"], SPAN_FIELDS), **_calendar()),
    ]
    fields = [_ratio("cumulative_return"), *(_count(name) for name in SPAN_FIELDS)]
    data = "date,asset,price,notes\n2025-01-01,A,100,noted\n2025-01-02,A,500,\n2025-01-03,A,110,\n"

    bundle = m3_run(_plan(steps, fields), data)

    assert tuple(_values(bundle)[name] for name in SPAN_FIELDS) == (2, 0, 1)
    fill_audit = next(entry for entry in bundle.replay_manifest["step_audit"] if entry["op"] == "fillna")
    assert fill_audit["affected_rows"] == 1
    assert fill_audit["per_column_filled"] == {"c04": 1}


def test_volatility_ignores_nonpositive_undated_rows(m3_run):
    step = _metric("data", _call("annual_volatility", ["c02"], ["return_days", "return_coverage"], **ANNUAL),
                   **_calendar())
    fields = [_ratio("annual_volatility", nullable=True), _count("return_days"), _ratio("return_coverage")]
    data = "date,price\n2025-01-01,100\n2025-01-02,110\n2025-01-03,132\n,0\n"

    values = _values(m3_run(_plan([step], fields), data))

    assert values["annual_volatility"] == pytest.approx(math.sqrt(252 / 200))
    assert values["return_days"] == 2
    assert values["return_coverage"] == 1.0


def test_scalar_decimal_roe_denominator_cannot_be_rounded_to_fit(m3_run):
    steps = [
        _single_row("data", income="c01", opening="c02", closing="c03"),
        _metric("single", _call("roe", ["income", "opening", "closing"], ["average_equity"])),
    ]
    plan = _plan(steps, [_ratio("roe"), _field("average_equity")])

    with pytest.raises(dsl_engine.DslLimitError, match="Plain decimal exceeds 64 characters"):
        m3_run(plan, "income,opening,closing\n1e-62,1e-62,2e-62\n")


def test_verifier_rejects_reversed_drawdown_dates_through_projection(m3_run):
    steps = [
        _metric("data", _call("max_drawdown", ["c02"], ["peak", "trough"], output="dd"), date_column="c01"),
        _step("projected", "select", "metric", columns=["dd", "peak", "trough"]),
        _step("ordered", "sort", "projected", order_by=[{"column_id": "trough", "direction": "asc"}]),
    ]
    plan = _plan(steps, [
        _field("max_drawdown", source="dd"), _field("peak_date", "string", source="peak"),
        _field("trough_date", "string", source="trough"),
    ])

    def reverse_dates(candidate):
        fields = candidate["output"]["fields"]
        assert Decimal(fields["max_drawdown"]["value"]) == Decimal("0.20")
        fields["peak_date"]["value"], fields["trough_date"]["value"] = (
            fields["trough_date"]["value"], fields["peak_date"]["value"],
        )

    with pytest.raises(VerificationError) as error:
        m3_run(plan, "date,price\n2025-01-01,100\n2025-01-02,80\n", edit_candidate=reverse_dates)

    assert error.value.code == "INVARIANT_VIOLATION"


def test_verifier_rejects_invalid_scalar_timestamp(m3_run):
    plan = _plan([_single_row("data", last="c01")], [_field("last", "string")])

    def replace_timestamp(candidate):
        candidate["output"]["fields"]["last"]["value"] = "not a timestamp"

    with pytest.raises(VerificationError) as error:
        m3_run(plan, "timestamp\n2025-01-01T11:00:00Z\n", edit_candidate=replace_timestamp)

    assert error.value.code == "SCHEMA_INVALID"


def test_table_roe_discloses_each_unavailability_reason(m3_run, tmp_path):
    step = _metric("data", _call("roe", ["c02", "c03", "c04"]), columns=["c01"])
    fields = [_field("company_id", "string", source="c01"), _ratio("roe", nullable=True)]
    data = "company_id,income,opening,closing\nB,,2,4\nA,3,-2,4\n"

    bundle = m3_run(_plan([step], fields, keys=["company_id"]), data)

    assert bundle.table_data["rows"] == [{"company_id": "A", "roe": None}, {"company_id": "B", "roe": None}]
    replay = json.loads((bundle.published_dir / "replay.json").read_bytes())
    assert next(entry for entry in replay["step_audit"] if entry["op"] == "metric_diagnostics") == {
        "step_id": "metric", "op": "metric_diagnostics", "unavailable_cells": [
            {"row_index": 0, "key": {"company_id": "A"}, "field": "roe", "reason_code": "nonpositive_equity"},
            {"row_index": 1, "key": {"company_id": "B"}, "field": "roe", "reason_code": "missing_input"},
        ],
    }
    answer = synthesize_answer(bundle)
    summary = next(block.text for block in answer.blocks if block.claim_id == "table_summary")
    assert all(item in summary for item in ("roe", "nonpositive_equity", "missing_input"))
    result = build_attempt_from_bundle(bundle, task_id="roe_reasons", submission_dir=tmp_path)["result"]
    assert extract_extra_claims(answer, result, bundle) == []


def _benchmark_plan(task_id):
    nav, corp = "nav_daily", "corp_financials"
    if task_id == "L3-01":
        return nav, _plan([
            _filter(nav, "A01"), _clean("selected", nav, price="c04"),
            _metric("cleaned", _call("cumulative_return", ["c04"], SPAN_FIELDS),
                    _call("annualized_return", ["c04"], **ANNUAL), **_calendar(nav)),
        ], [_ratio("cumulative_return"), _ratio("annualized_return"), *(_count(name) for name in SPAN_FIELDS)])
    if task_id == "L3-02":
        return nav, _plan([
            _filter(nav, "A02"), _clean("selected", nav, price="c04"),
            _metric("cleaned", _call("max_drawdown", ["c04"], ["peak_date", "trough_date"]), **_calendar(nav)),
        ], [_ratio("max_drawdown"), _field("peak_date", "string"), _field("trough_date", "string")])
    if task_id == "L3-03":
        return nav, _plan([
            _filter(nav, "A03"),
            _metric("selected", _call("sharpe", ["c04"], ["return_days", "return_coverage"], output="sharpe_ratio",
                                     risk_free=_risk_free("already_periodic", "c07"), **ANNUAL), **_calendar(nav)),
        ], [_ratio("sharpe_ratio"), _count("return_days"), _ratio("return_coverage")])
    if task_id == "L3-04":
        return corp, _plan([
            _shift(corp, columns=["c11"], aliases=["opening_equity"]), _filter("shifted", "2025Q4"),
            _filter("selected", ["C01", "C04", "C07"], id_="companies", column="c01"),
            _metric("companies", _call("roe", ["c08", "opening_equity", "c11"]), columns=["c01"]),
        ], [_field("company_id", "string", source="c01"), _ratio("roe")], keys=["company_id"])
    if task_id == "L3-05":
        return corp, _plan([
            _shift(corp, id_="yoy", offset=4, columns=["c07"], aliases=["previous_year"]),
            _shift("yoy", columns=["c07"], aliases=["previous_quarter"]),
            _filter("shifted", "2025Q4"), _filter("selected", "C03", id_="company", column="c01"),
            _single_row("company", current="c07", base_year="previous_year", base_quarter="previous_quarter"),
            _metric("single", _call("relative_change", ["current", "base_year"], output="revenue_yoy"),
                    _call("relative_change", ["current", "base_quarter"], output="revenue_qoq")),
        ], [_ratio("revenue_yoy"), _ratio("revenue_qoq")])
    assert task_id == "L3-06"
    steps = [_filter(nav, "A01"), _clean("selected", nav, price="c04"), _step(
        "benchmark", "deduplicate", nav, deduplicate={
            "keys": ["c01"], "order_by": [{"column_id": "c02", "direction": "asc"}], "keep": "first",
        },
    )]
    steps.extend(_paired_returns("cleaned", "benchmark", "c04", "c06", nav))
    return nav, _plan(steps, [_ratio("pearson_r"), _count("paired_days")])


@pytest.mark.parametrize("task_id", [f"L3-{i:02d}" for i in range(1, 7)])
def test_benchmark_financial_plans_verify_and_synthesize_without_extra_claims(m3_run, tmp_path, task_id):
    dataset, plan = _benchmark_plan(task_id)
    bundle = m3_run(plan, DATA / f"{dataset}.csv")
    answer = synthesize_answer(bundle)
    attempt = build_attempt_from_bundle(bundle, task_id=task_id, submission_dir=tmp_path / "submission")
    result = attempt["result"]
    assert (result["kind"], result["status"]) == (plan.result.kind, "ok")
    assert answer.status == "completed"
    assert answer.published.verification_level == "verified_dsl"
    assert 2 <= len(answer.blocks) <= 8
    assert all(0 < len(block.text) <= 800 and block.evidence for block in answer.blocks)
    assert extract_extra_claims(answer, result, bundle) == []
    if task_id == "L3-04":
        assert result["units"] == {"roe": "ratio"}
        assert [row["company_id"] for row in result["rows"]] == ["C01", "C04", "C07"]
        assert all(set(row) == {"company_id", "roe"} and math.isfinite(row["roe"]) for row in result["rows"])
        return
    assert result["fields"].keys() == {field.field for field in plan.result.fields}
    facts = {fact.metric_id: fact for fact in bundle.manifest.metrics}
    evidence = {
        ref.entry_id: (ref.artifact_id, ref.artifact_sha256)
        for block in answer.blocks[1:] for ref in block.evidence
    }
    assert evidence.keys() == result["fields"].keys()
    for field in plan.result.fields:
        item = result["fields"][field.field]
        value = item["value"]
        if field.unit is None:
            assert set(item) == {"value"}
            assert date.fromisoformat(value).isoformat() == value
            assert field.field not in facts
            assert evidence[field.field] == (bundle.published.replay_id, bundle.replay_sha256)
            continue
        assert set(item) == {"value", "unit"} and item["unit"] == field.unit
        assert (type(value) is int and value >= 0) if field.type == "integer" else math.isfinite(value)
        assert facts[field.field].unit == item["unit"]
        assert evidence[field.field] == (bundle.published.result_id, bundle.published.result_sha256)
