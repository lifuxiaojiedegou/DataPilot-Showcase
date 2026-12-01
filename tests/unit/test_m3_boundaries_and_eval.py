"""Unit tests for M3 Step 2: L4 boundaries, validation, verification, and 24-task evaluation."""

import csv
import json
import runpy
import shutil
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agent_app.dsl.validator import PlanValidationError, validate_decision, validate_plan
from agent_app.eval_adapter import M3_TASK_IDS, build_attempt_from_bundle, run_m3_benchmark
from agent_app.graph.m1_graph import run_m1_graph
from agent_app.planner.fixtures import M3FixturePlanner
from agent_app.planner.service import plan_with_retries
from agent_app.runtime_core.dsl_engine import execute_dsl_job
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox.collector import CollectedOutput
from agent_app.sandbox.dsl_runner import DslRunOutcome
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.schemas import (
    AggregateItem, BoundaryAnswer, BoundaryDetails, BoundaryObservation, BoundaryPair,
    BoundaryRule, Context, Filter, Options, OutputSpec, PlanIn, PlanOut, ProfileOut,
    ResultField, Step, TerminalDecision,
)
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv
from agent_app.synthesize.templates import synthesize_answer
from agent_app.verify import verifier
from agent_app.verify.verifier import VerificationError, verify_and_publish

REPO = Path(__file__).resolve().parents[2]
BENCHMARK = REPO / "benchmark"
DATA = BENCHMARK / "data"
TRUSTED_IMAGE = "sha256:" + ("c" * 64)
PLANNING_DECISIONS = {"L4-01", "L4-02", "L4-05"}


def _benchmark_question(task_id):
    tasks = json.loads((BENCHMARK / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    return next(task["question"] for task in tasks if task["id"] == task_id)


def _profile_csv(path: Path, dataset_id: str, store: RunStore, inputs_root: Path):
    record = ingest_csv(path, store, inputs_root, session_id="s", dataset_id=dataset_id)
    raw = profile_csv_path(Path(record.stored_path), dataset_id=dataset_id, profile_id="p1")
    profile = ProfileOut.model_validate(raw)
    ctx = Context(
        run_id="run_test", datasets=[record.dataset], policy_id="m3",
        remaining_ms=60_000, plan_retry_count=0, heal_count=0,
    )
    return record, ctx, profile


def _run_local_dsl(plan: PlanOut, csv_path: Path, tmp_path: Path, *, dataset_id: str = "ds"):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    record, ctx, profile = _profile_csv(csv_path, dataset_id, store, tmp_path / "inputs")
    validated = validate_plan(plan, ctx=ctx, profiles={dataset_id: profile})
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir = tmp_path / "in"
    in_dir.mkdir(parents=True, exist_ok=True)
    (in_dir / f"{dataset_id}.csv").write_bytes(Path(record.stored_path).read_bytes())
    ticket = {
        "run_id": ctx.run_id,
        "datasets": [record.dataset.model_dump(mode="json")],
        "profiles": {dataset_id: profile.model_dump(mode="json")},
        "plan": validated.plan.model_dump(mode="json"),
        "plan_sha256": validated.plan_sha256,
        "basis_card": validated.basis_card.model_dump(mode="json"),
    }
    execute_dsl_job(ticket, in_dir, out_dir)
    outputs = {}
    for file_path in out_dir.iterdir():
        data = file_path.read_bytes()
        outputs[file_path.name] = CollectedOutput(data=data, sha256=sha256(data).hexdigest())
    store.create_run(
        ctx.run_id, session_id="s", dataset_id=record.dataset_id, dataset_version=record.version,
        attempt=1, staging_dir=tmp_path / "staging",
    )
    outcome = DslRunOutcome(
        run_id=ctx.run_id, plan_sha256=validated.plan_sha256, image_digest=TRUSTED_IMAGE,
        dataset_identities=((record.dataset, record.version),), outputs=outputs,
        elapsed_ms=10.0, container_start_ms=1.0, exec_ms=5.0, collect_ms=2.0, cleanup_ms=1.0,
    )
    return outcome, validated, [record], store


def _fixture_plan(task_id, csv_path, tmp_path):
    store = RunStore(tmp_path / "fixture.sqlite")
    store.init_db()
    _, ctx, profile = _profile_csv(csv_path, csv_path.stem, store, tmp_path / "fixture_inputs")
    plan = M3FixturePlanner().propose_plan(PlanIn(
        ctx=ctx, question=_benchmark_question(task_id), available_columns=profile.columns[:24], catalog_id="m3",
    ))
    assert isinstance(plan, PlanOut)
    return plan, ctx, {csv_path.stem: profile}


def _verify(executed, published_root):
    outcome, validated, records, store = executed
    return verify_and_publish(
        outcome, validated=validated, dataset_records=records, published_root=published_root, store=store,
    )


def _replace_result(outcome, payload):
    data = json.dumps(payload, separators=(",", ":")).encode()
    outcome.outputs["result.json"] = CollectedOutput(data=data, sha256=sha256(data).hexdigest())


def _boundary_audit(payload):
    return next(entry for entry in payload["step_audit"] if entry["op"] == "boundary")


def test_boundary_answer_schema_allof_constraints():
    missing = BoundaryAnswer(
        outcome=BoundaryPair(status="refused", reason_code="missing_field"),
        details=BoundaryDetails(missing_fields=["customer_age"]),
        published=None,
    )
    assert missing.details.missing_fields == ["customer_age"]

    with pytest.raises(ValidationError):
        BoundaryAnswer(
            outcome=BoundaryPair(status="refused", reason_code="missing_field"),
            details=BoundaryDetails(),
            published=None,
        )
    with pytest.raises(ValidationError):
        BoundaryAnswer(
            outcome=BoundaryPair(status="empty", reason_code="no_matching_rows"),
            details=BoundaryDetails(matched_rows=1),
            published=None,
        )
    with pytest.raises(ValidationError):
        BoundaryAnswer(
            outcome=BoundaryPair(status="clarification", reason_code="ambiguous_metric"),
            details=BoundaryDetails(),
            published=None,
        )
    with pytest.raises(ValidationError):
        BoundaryAnswer(
            outcome=BoundaryPair(status="undefined", reason_code="zero_denominator"),
            details=BoundaryDetails(observed_fields=[
                BoundaryObservation(field="roe", value=None, unit="ratio"),
                BoundaryObservation(field="roe", value=None, unit="ratio"),
            ]),
            published=None,
        )


def test_validate_decision_enforces_full_catalog_and_planning_only(tmp_path):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    _, ctx, profile = _profile_csv(DATA / "retail_orders.csv", "retail_orders", store, tmp_path / "inputs")
    profiles = {"retail_orders": profile}

    valid_missing = TerminalDecision(
        route="decision",
        decision=BoundaryPair(status="refused", reason_code="missing_field"),
        detail_ids=["customer_age"],
    )
    answer = validate_decision(valid_missing, ctx=ctx, profiles=profiles, question=_benchmark_question("L4-01"))
    assert answer.outcome.reason_code == "missing_field"
    assert answer.details.missing_fields == ["customer_age"]
    assert answer.published is None

    # Rejects claiming an existing column is missing (checks full catalog label and ID).
    for existing in ("amount_cny", "c06"):
        bad = TerminalDecision(
            route="decision",
            decision=BoundaryPair(status="refused", reason_code="missing_field"),
            detail_ids=[existing],
        )
        with pytest.raises(PlanValidationError) as exc:
            validate_decision(bad, ctx=ctx, profiles=profiles, question=f"统计 {existing}")
        assert exc.value.code == "SCHEMA_INVALID"

    # Rejects non-empty detail_ids on unsupported_forecast.
    with pytest.raises(PlanValidationError) as exc:
        validate_decision(
            TerminalDecision(
                route="decision",
                decision=BoundaryPair(status="refused", reason_code="unsupported_forecast"),
                detail_ids=["extra"],
            ),
            ctx=ctx, profiles=profiles, question=_benchmark_question("L4-02"),
        )
    assert exc.value.code == "SCHEMA_INVALID"

    # Rejects execution-time boundaries as TerminalDecision shortcuts.
    for status, reason in (
        ("empty", "no_matching_rows"),
        ("undefined", "zero_denominator"),
        ("unavailable", "no_published_report"),
    ):
        with pytest.raises(PlanValidationError) as exc:
            validate_decision(
                TerminalDecision(
                    route="decision",
                    decision=BoundaryPair(status=status, reason_code=reason),
                    detail_ids=[],
                ),
                ctx=ctx, profiles=profiles, question="统计订单总行数",
            )
        assert exc.value.code == "POLICY_DENIED"


@pytest.mark.parametrize(("status", "reason", "details", "question"), [
    ("refused", "missing_field", ["customer_age"], "统计订单总行数"),
    ("refused", "missing_field", ["customer_age"], "统计 vip_customer_age 和 customer_age_approx"),
    ("refused", "missing_field", ["customer_age", "customer_tier"], "统计 CUSTOMER_AGE"),
    ("refused", "unsupported_forecast", [], "统计订单总行数"),
    ("refused", "unsupported_forecast", [], "Count the forecasting_errors column"),
    ("clarification", "ambiguous_metric", ["comparison_metric"], "统计订单总行数"),
    ("clarification", "ambiguous_metric", ["comparison_metric"], "按订单总行数，哪个地区最好？"),
    ("clarification", "ambiguous_metric", ["comparison_metric"], "Which order is best by AMOUNT_CNY?"),
])
def test_rejects_ungrounded_planning_decision(tmp_path, status, reason, details, question):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    _, ctx, profile = _profile_csv(DATA / "retail_orders.csv", "retail_orders", store, tmp_path / "inputs")
    decision = TerminalDecision(route="decision", decision=BoundaryPair(status=status, reason_code=reason), detail_ids=details)
    with pytest.raises(PlanValidationError) as exc:
        validate_decision(decision, ctx=ctx, profiles={"retail_orders": profile}, question=question)
    assert exc.value.code == "POLICY_DENIED"


def test_missing_fields_grounded_in_case_insensitive_ascii_and_rfc_id_enforced(tmp_path):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    _, ctx, profile = _profile_csv(DATA / "retail_orders.csv", "retail_orders", store, tmp_path / "inputs")
    decision = TerminalDecision(
        route="decision", decision=BoundaryPair(status="refused", reason_code="missing_field"),
        detail_ids=["customer_age", "customer_tier"],
    )
    answer = validate_decision(
        decision, ctx=ctx, profiles={"retail_orders": profile}, question="统计CUSTOMER_AGE和customer_tier",
    )
    assert answer.details.missing_fields == decision.detail_ids
    with pytest.raises(ValidationError):
        TerminalDecision(
            route="decision", decision=BoundaryPair(status="refused", reason_code="missing_field"),
            detail_ids=["客户等级"],
        )


def test_dual_mode_empty_rows_boundary_triggers_on_empty_and_completes_on_non_empty(tmp_path):
    def build_plan(start_date: str, end_date: str) -> PlanOut:
        return PlanOut(
            route="dsl",
            steps=[
                Step(id="s1", op="filter", inputs=["ds"], columns=[], options=Options(filters=[
                    Filter(column_id="c03", operator="gte", value=start_date),
                    Filter(column_id="c03", operator="lte", value=end_date),
                    Filter(column_id="c05", operator="eq", value="华东"),
                    Filter(column_id="c07", operator="eq", value=0),
                    Filter(column_id="c06", operator="is_not_null", value=None),
                ])),
                Step(id="s2", op="aggregate", inputs=["s1"], columns=[], options=Options(group_by=[], aggregations=[
                    AggregateItem(output="matched_rows", reducer="count", column=None, count_mode="rows", filters=[], quantile=None),
                    AggregateItem(output="average_amount_cny", reducer="mean", column="c06", count_mode=None, filters=[], quantile=None),
                ])),
            ],
            boundary=BoundaryRule(
                when="empty_rows", step_id="s1", observed_field=None,
                outcome=BoundaryPair(status="empty", reason_code="no_matching_rows"),
            ),
            result=OutputSpec(
                kind="scalar", source="s2",
                fields=[
                    ResultField(field="matched_rows", source_field="matched_rows", type="integer", unit="count", nullable=False),
                    ResultField(field="average_amount_cny", source_field="average_amount_cny", type="number", unit="CNY", nullable=True),
                ],
                key_columns=[], order_by=[], chart=None,
            ),
        )

    # Empty date window triggers BoundaryAnswer.
    outcome, validated, records, store = _run_local_dsl(
        build_plan("2026-01-01", "2026-01-31"), DATA / "retail_orders.csv", tmp_path / "empty",
    )
    bundle = verify_and_publish(
        outcome, validated=validated, dataset_records=records, published_root=tmp_path / "empty" / "pub", store=store,
    )
    answer = synthesize_answer(bundle)
    assert isinstance(answer, BoundaryAnswer)
    assert (answer.outcome.status, answer.outcome.reason_code) == ("empty", "no_matching_rows")
    assert answer.details.matched_rows == 0
    assert answer.published is not None
    obs = {item.field: item for item in answer.details.observed_fields}
    assert obs["matched_rows"].value == 0 and obs["average_amount_cny"].value is None

    # Non-empty date window returns ordinary CompletedAnswer.
    outcome2, validated2, records2, store2 = _run_local_dsl(
        build_plan("2025-11-01", "2025-11-30"), DATA / "retail_orders.csv", tmp_path / "nonempty",
    )
    bundle2 = verify_and_publish(
        outcome2, validated=validated2, dataset_records=records2, published_root=tmp_path / "nonempty" / "pub", store=store2,
    )
    answer2 = synthesize_answer(bundle2)
    assert not isinstance(answer2, BoundaryAnswer)
    assert answer2.status == "completed"


def test_no_filing_at_cutoff_rejects_period_end_filter_and_leaked_values(tmp_path):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    _, ctx, profile = _profile_csv(DATA / "corp_financials.csv", "corp_financials", store, tmp_path / "inputs")

    bad_plan = PlanOut(
        route="dsl",
        steps=[
            Step(id="s1", op="filter", inputs=["corp_financials"], columns=[], options=Options(filters=[
                Filter(column_id="c01", operator="eq", value="C01"),
                Filter(column_id="c02", operator="eq", value="2024Q1"),
                Filter(column_id="c03", operator="lte", value="2024-03-31"),  # period_end instead of published_at!
            ])),
            Step(id="s2", op="aggregate", inputs=["s1"], columns=[], options=Options(group_by=[], aggregations=[
                AggregateItem(output="net_income_cny", reducer="min", column="c08", count_mode=None, filters=[], quantile=None),
            ])),
        ],
        boundary=BoundaryRule(
            when="no_filing_at_cutoff", step_id="s1", observed_field=None,
            outcome=BoundaryPair(status="unavailable", reason_code="no_published_report"),
        ),
        result=OutputSpec(
            kind="decision", source="s2",
            fields=[ResultField(field="net_income_cny", source_field="net_income_cny", type="decimal", unit="CNY", nullable=True)],
            key_columns=[], order_by=[], chart=None,
        ),
    )
    with pytest.raises(PlanValidationError) as exc:
        validate_plan(bad_plan, ctx=ctx, profiles={"corp_financials": profile})
    assert exc.value.code == "POLICY_DENIED"

    # Tampered executor leaking a non-null net_income_cny under no_published_report is rejected by VERIFY.
    good_plan = bad_plan.model_copy(deep=True)
    good_plan.steps[0].options.filters[2].column_id = "c04"  # published_at
    outcome, validated, records, store2 = _run_local_dsl(
        good_plan, DATA / "corp_financials.csv", tmp_path / "tamper", dataset_id="corp_financials",
    )
    payload = json.loads(outcome.outputs["result.json"].data)
    payload["output"]["fields"]["net_income_cny"]["value"] = "94189913"
    payload["metrics"][0]["canonical_value"] = "94189913"
    payload["metrics"][0]["status"] = "ok"
    payload["metrics"][0]["reason_code"] = None
    tampered_bytes = json.dumps(payload, separators=(",", ":")).encode()
    outcome.outputs["result.json"] = CollectedOutput(data=tampered_bytes, sha256=sha256(tampered_bytes).hexdigest())
    with pytest.raises(VerificationError) as verr:
        verify_and_publish(
            outcome, validated=validated, dataset_records=records, published_root=tmp_path / "tamper" / "pub", store=store2,
        )
    assert verr.value.code == "INVARIANT_VIOLATION"


@pytest.mark.parametrize("operator", ["eq", "gt", "gte", "in"])
@pytest.mark.parametrize("keep_upper_bound", [False, True])
def test_no_filing_at_cutoff_rejects_restrictive_publication_filters(tmp_path, operator, keep_upper_bound):
    plan, ctx, profiles = _fixture_plan("L4-06", DATA / "corp_financials.csv", tmp_path)
    source = plan.steps[0]
    value = source.options.filters[-1].value
    if not keep_upper_bound:
        source.options.filters.pop()
    source.options.filters.append(Filter(column_id="c04", operator=operator, value=[value] if operator == "in" else value))
    plan.steps.insert(1, Step(id="projected", op="select", inputs=[source.id], columns=["c08"], options=Options()))
    plan.steps[-1].inputs = ["projected"]
    plan.boundary.step_id = "projected"
    with pytest.raises(PlanValidationError) as exc:
        validate_plan(plan, ctx=ctx, profiles=profiles)
    assert exc.value.code == "POLICY_DENIED"


@pytest.mark.parametrize(("task_id", "dataset_id", "reason", "expected_fields"), [
    ("L4-03", "retail_orders", "no_matching_rows", {"matched_rows": 1, "average_amount_cny": 149.0}),
    ("L4-04", "corp_financials", "zero_denominator", {"roe": -0.20307166, "average_equity_cny": "100000000"}),
    ("L4-06", "corp_financials", "no_published_report", {"net_income_cny": "94189913"}),
])
def test_l4_fixture_plans_verify_both_boundary_and_scalar(tmp_path, task_id, dataset_id, reason, expected_fields):
    csv_path = DATA / f"{dataset_id}.csv"
    plan, _, _ = _fixture_plan(task_id, csv_path, tmp_path)
    assert plan.result.kind == "scalar"
    baseline = _run_local_dsl(plan, csv_path, tmp_path / "baseline", dataset_id=dataset_id)
    bundle = _verify(baseline, tmp_path / "baseline" / "published")
    assert bundle.output_kind == "decision"
    answer = synthesize_answer(bundle)
    assert isinstance(answer, BoundaryAnswer) and answer.outcome.reason_code == reason

    with csv_path.open(encoding="utf-8", newline="") as handle:
        columns, *rows = csv.reader(handle)
    if task_id == "L4-03":
        rows = [rows[0]]
        rows[0][2] = "2026-01-01"
        rows[0][4] = "华东"
    elif task_id == "L4-04":
        rows = [row for row in rows if row[:2] in (["C10", "2025Q3"], ["C10", "2025Q4"])]
        next(row for row in rows if row[1] == "2025Q3")[10] = "100000000"
    else:
        rows = [row for row in rows if row[:2] == ["C01", "2024Q1"]]
        rows[0][3] = "2024-03-30"
    adjusted_path = tmp_path / csv_path.name
    with adjusted_path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([columns, *rows])

    adjusted = _run_local_dsl(plan, adjusted_path, tmp_path / "adjusted", dataset_id=dataset_id)
    bundle = _verify(adjusted, tmp_path / "adjusted" / "published")
    assert bundle.output_kind == "scalar"
    assert synthesize_answer(bundle).status == "completed"
    attempt = build_attempt_from_bundle(bundle, task_id=task_id, submission_dir=tmp_path)
    assert attempt["result"]["kind"] == "scalar"
    assert attempt["evidence"]["verification_level"] == "verified_dsl"
    for name, expected in expected_fields.items():
        assert attempt["result"]["fields"][name]["value"] == expected


@pytest.mark.parametrize(("task_id", "dataset_id"), [("L4-03", "retail_orders"), ("L4-06", "corp_financials")])
def test_row_count_boundaries_reject_leaked_observed_value(tmp_path, task_id, dataset_id):
    csv_path = DATA / f"{dataset_id}.csv"
    plan, _, _ = _fixture_plan(task_id, csv_path, tmp_path)
    executed = _run_local_dsl(plan, csv_path, tmp_path / "run", dataset_id=dataset_id)
    outcome = executed[0]
    payload = json.loads(outcome.outputs["result.json"].data)
    _boundary_audit(payload)["observed_value"] = "94189913"
    _replace_result(outcome, payload)
    with pytest.raises(VerificationError) as exc:
        _verify(executed, tmp_path / "published")
    assert exc.value.code == "INVARIANT_VIOLATION"


def _l404_local(tmp_path):
    csv_path = DATA / "corp_financials.csv"
    plan, _, _ = _fixture_plan("L4-04", csv_path, tmp_path)
    return _run_local_dsl(plan, csv_path, tmp_path / "run", dataset_id=csv_path.stem)


@pytest.mark.parametrize("observed", ["0", "0.0", "0.00"])
def test_zero_average_equity_accepts_decimal_zero(tmp_path, observed):
    executed = _l404_local(tmp_path)
    outcome = executed[0]
    payload = json.loads(outcome.outputs["result.json"].data)
    _boundary_audit(payload)["observed_value"] = observed
    _replace_result(outcome, payload)
    bundle = _verify(executed, tmp_path / "published")
    assert bundle.output_kind == "decision"
    assert bundle.boundary.reason_code == "zero_denominator"


@pytest.mark.parametrize("audit_change", [
    {"observed_value": "1"},
    {"observed_value": None},
    {"step_row_count": 2},
    {"step_row_count": 2, "triggered": False, "observed_value": "1"},
    {"triggered": False, "observed_value": "0.00"},
])
def test_zero_average_equity_rejects_inconsistent_trigger_audit(tmp_path, audit_change):
    executed = _l404_local(tmp_path)
    outcome = executed[0]
    payload = json.loads(outcome.outputs["result.json"].data)
    _boundary_audit(payload).update(audit_change)
    _replace_result(outcome, payload)
    with pytest.raises(VerificationError) as exc:
        _verify(executed, tmp_path / "published")
    assert exc.value.code == "INVARIANT_VIOLATION"


@pytest.mark.parametrize("bad_projection", ["other_roe", "nonnullable_roe", "missing_roe", "missing_average"])
def test_zero_average_equity_requires_fields_from_triggering_call(tmp_path, bad_projection):
    plan, ctx, profiles = _fixture_plan("L4-04", DATA / "corp_financials.csv", tmp_path)
    roe, average, *equity = plan.result.fields
    if bad_projection == "other_roe":
        trigger_call = plan.steps[-1].options.metrics[0]
        plan.steps[-1].options.metrics.append(trigger_call.model_copy(update={
            "output": "unrelated_roe", "auxiliary_outputs": [],
            "fields": [trigger_call.fields[0], trigger_call.fields[2], trigger_call.fields[2]],
        }))
        plan.result.fields = [roe.model_copy(update={"field": "triggering_roe"}), average, *equity,
                              roe.model_copy(update={"field": "RoE", "source_field": "unrelated_roe"})]
    elif bad_projection == "nonnullable_roe":
        plan.result.fields.append(roe.model_copy(update={"field": "second_roe", "nullable": False}))
    elif bad_projection == "missing_roe":
        plan.result.fields.remove(roe)
    else:
        plan.result.fields.remove(average)
    with pytest.raises(PlanValidationError, match="(?i)roe|average equity"):
        validate_plan(plan, ctx=ctx, profiles=profiles)


def test_zero_average_equity_rejects_contradictory_opening_and_closing(tmp_path):
    executed = _l404_local(tmp_path)
    outcome = executed[0]
    payload = json.loads(outcome.outputs["result.json"].data)
    field = "opening_equity_cny"
    payload["output"]["fields"][field]["value"] = "-99999999"
    next(fact for fact in payload["metrics"] if fact["metric_id"] == field)["canonical_value"] = "-99999999"
    _replace_result(outcome, payload)
    with pytest.raises(VerificationError, match="(?i)equity") as exc:
        _verify(executed, tmp_path / "published")
    assert exc.value.code == "INVARIANT_VIOLATION"


def test_zero_average_equity_verifier_rejects_tampered_roe(tmp_path):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    record, ctx, profile = _profile_csv(DATA / "corp_financials.csv", "corp_financials", store, tmp_path / "inputs")
    plan = M3FixturePlanner().propose_plan(PlanIn(
        ctx=ctx, question="L4-04", available_columns=profile.columns[:24], catalog_id="m3",
    ))
    assert isinstance(plan, PlanOut)
    outcome, validated, records, store2 = _run_local_dsl(
        plan, DATA / "corp_financials.csv", tmp_path / "l404", dataset_id="corp_financials",
    )
    payload = json.loads(outcome.outputs["result.json"].data)
    payload["output"]["fields"]["roe"]["value"] = 0.1
    roe_fact = next(item for item in payload["metrics"] if item["metric_id"] == "roe")
    roe_fact["canonical_value"] = "0.1"
    roe_fact["status"] = "ok"
    roe_fact["reason_code"] = None
    tampered_bytes = json.dumps(payload, separators=(",", ":")).encode()
    outcome.outputs["result.json"] = CollectedOutput(data=tampered_bytes, sha256=sha256(tampered_bytes).hexdigest())
    with pytest.raises(VerificationError) as verr:
        verify_and_publish(
            outcome, validated=validated, dataset_records=records, published_root=tmp_path / "l404" / "pub", store=store2,
        )
    assert verr.value.code == "INVARIANT_VIOLATION"


def test_planning_decision_graph_records_sqlite_and_trace_with_retry(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    record = ingest_csv(DATA / "retail_orders.csv", store, tmp_path / "inputs", session_id="s1", dataset_id="retail_orders")
    profile = ProfileOut.model_validate(profile_csv_path(Path(record.stored_path), dataset_id="retail_orders", profile_id="p1"))

    def fake_profile(*args, **kwargs):
        return Mock(profile=profile, container_triggered=False)

    monkeypatch.setattr("agent_app.graph.m1_graph.run_profile_dataset", fake_profile)
    question = _benchmark_question("L4-01")
    outcome = run_m1_graph(
        executor=Mock(), store=store, image_id=TRUSTED_IMAGE,
        planner=M3FixturePlanner(fault_task_ids={"L4-01"}),
        session_id="s1", question=question, dataset_records=[record],
        published_root=tmp_path / "published", logs_root=tmp_path / "logs", inputs_root=tmp_path / "inputs",
    )
    assert outcome.status == "completed"
    assert outcome.plan_retry_count == 1
    assert outcome.dsl_run_count == 0
    assert outcome.heal_count == 0
    assert outcome.container_triggered is False
    assert outcome.bundle is None
    assert isinstance(outcome.answer, BoundaryAnswer)
    assert (outcome.answer.outcome.status, outcome.answer.outcome.reason_code) == ("refused", "missing_field")
    row = store.get_run(outcome.run_id)
    assert row is not None and row["status"] == "SUCCEEDED"
    events = [json.loads(line) for line in outcome.trace_path.read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "terminal"
    assert events[-1]["route"] == "decision"
    assert events[-1]["reason_code"] == "missing_field"

    # Also verify plan_with_retries accepts TerminalDecision directly.
    ctx = Context(run_id="run_p", datasets=[record.dataset], policy_id="m3", remaining_ms=60_000, plan_retry_count=0, heal_count=0)
    plan_in = PlanIn(ctx=ctx, question=question, available_columns=profile.columns[:24], catalog_id="m3")
    planning = plan_with_retries(M3FixturePlanner(fault_task_ids={"L4-01"}), plan_in, profiles={"retail_orders": profile})
    assert planning.plan_retry_count == 1 and planning.boundary_answer is not None


def test_interrupt_after_planning_decision_commit_reverts_success(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    record, ctx, profile = _profile_csv(DATA / "retail_orders.csv", "retail_orders", store, tmp_path / "inputs")
    monkeypatch.setattr("agent_app.graph.m1_graph.run_profile_dataset", Mock(
        return_value=Mock(profile=profile, container_triggered=False),
    ))
    real_record = store.record_completed_decision_run

    def interrupt_after_commit(*args, **kwargs):
        real_record(*args, **kwargs)
        assert store.get_run(ctx.run_id)["status"] == "SUCCEEDED"
        raise KeyboardInterrupt

    monkeypatch.setattr(store, "record_completed_decision_run", interrupt_after_commit)
    with pytest.raises(KeyboardInterrupt):
        run_m1_graph(
            executor=Mock(), store=store, image_id=TRUSTED_IMAGE, planner=M3FixturePlanner(),
            session_id="s", question=_benchmark_question("L4-01"), dataset_records=[record],
            run_id=ctx.run_id, published_root=tmp_path / "published", logs_root=tmp_path / "logs",
            inputs_root=tmp_path / "inputs",
        )
    row = store.get_run(ctx.run_id)
    assert (row["status"], row["published_dir"]) == ("FAILED", None)
    assert store.list_artifacts(ctx.run_id) == []


@pytest.mark.parametrize(("interrupt_after_commit", "cleanup_blocked"), [
    (False, False), (False, True), (True, True),
])
def test_interrupt_after_publication_rename_rolls_back_or_defers_cleanup(
    tmp_path, monkeypatch, interrupt_after_commit, cleanup_blocked,
):
    executed = _l404_local(tmp_path)
    outcome, _, _, store = executed
    root = tmp_path / "published"
    destination = root / outcome.run_id

    if interrupt_after_commit:
        real_publish = store.publish_run_artifacts

        def interrupt_commit(*args, **kwargs):
            real_publish(*args, **kwargs)
            assert store.get_run(outcome.run_id)["status"] == "SUCCEEDED"
            raise KeyboardInterrupt

        monkeypatch.setattr(store, "publish_run_artifacts", interrupt_commit)
    else:
        real_publish = verifier._publish_files

        def interrupt_rename(*args, **kwargs):
            real_publish(*args, **kwargs)
            assert (destination / "manifest.json").is_file()
            assert store.get_run(outcome.run_id)["status"] == "RUNNING"
            raise KeyboardInterrupt

        monkeypatch.setattr(verifier, "_publish_files", interrupt_rename)

    real_rmtree = shutil.rmtree

    def blocked_rmtree(path, *args, **kwargs):
        if Path(path) == destination:
            raise PermissionError("publication cleanup blocked")
        return real_rmtree(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        if cleanup_blocked:
            patch.setattr(shutil, "rmtree", blocked_rmtree)
        with pytest.raises(KeyboardInterrupt):
            _verify(executed, root)
    row = store.get_run(outcome.run_id)
    assert row["status"] == ("INTERRUPTED" if cleanup_blocked and not interrupt_after_commit else "FAILED")
    assert row["published_dir"] == (str(destination) if cleanup_blocked else None)
    assert store.list_artifacts(outcome.run_id) == []
    assert destination.exists() == cleanup_blocked

    if cleanup_blocked:
        assert [row["run_id"] for row in store.list_interrupted_publications()] == [outcome.run_id]
        client = Mock()
        client.containers.list.return_value = []
        with SandboxExecutor(client, store, tmp_path / "run", lock_path=tmp_path / "sandbox.lock") as executor:
            executor.startup_cleanup(run_preflight=False)
        assert not destination.exists()
        assert store.get_run(outcome.run_id)["published_dir"] is None
        assert store.list_interrupted_publications() == []


@pytest.fixture
def local_m3_benchmark(tmp_path, monkeypatch):
    import agent_app.runtime_core.dsl_engine as dsl_engine_mod

    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()

    # Stub matplotlib bar render so unit test runs without container CJK font.
    def fake_bar(plot_data, path: Path) -> None:
        import struct, zlib
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
            + chunk(b"IEND", b"")
        )
        path.write_bytes(png)

    monkeypatch.setattr(dsl_engine_mod, "render_bar_chart", fake_bar)

    def local_profile(executor, store_arg, image_id, *, session_id, dataset_id, dataset_version, inputs_root, deadline_monotonic):
        row = store_arg.get_dataset(session_id, dataset_id, dataset_version)
        prof = ProfileOut.model_validate(profile_csv_path(Path(row["stored_path"]), dataset_id=dataset_id, profile_id="p1"))
        return Mock(profile=prof, container_triggered=False)

    def local_dsl(executor, store_arg, image_id, *, session_id, ctx, validated, profiles, inputs_root, **kwargs):
        out_dir = tmp_path / "dsl_out" / ctx.run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        in_dir = tmp_path / "dsl_in" / ctx.run_id
        in_dir.mkdir(parents=True, exist_ok=True)
        identities = []
        for dataset in ctx.datasets:
            row = store_arg.get_dataset(session_id, dataset.id, 1)
            src = Path(row["stored_path"])
            (in_dir / f"{dataset.id}.csv").write_bytes(src.read_bytes())
            identities.append((dataset, row["version"]))
        ticket = {
            "run_id": ctx.run_id,
            "datasets": [dataset.model_dump(mode="json") for dataset in ctx.datasets],
            "profiles": {key: value.model_dump(mode="json") for key, value in profiles.items()},
            "plan": validated.plan.model_dump(mode="json"),
            "plan_sha256": validated.plan_sha256,
            "basis_card": validated.basis_card.model_dump(mode="json"),
        }
        execute_dsl_job(ticket, in_dir, out_dir)
        outputs = {
            p.name: CollectedOutput(data=(raw := p.read_bytes()), sha256=sha256(raw).hexdigest())
            for p in out_dir.iterdir()
        }
        first_ds, first_ver = identities[0]
        store_arg.create_run(
            ctx.run_id, session_id=session_id, dataset_id=first_ds.id, dataset_version=first_ver,
            attempt=1, staging_dir=out_dir,
        )
        return DslRunOutcome(
            run_id=ctx.run_id, plan_sha256=validated.plan_sha256, image_digest=TRUSTED_IMAGE,
            dataset_identities=tuple(identities), outputs=outputs,
            elapsed_ms=5.0, container_start_ms=0.0, exec_ms=4.0, collect_ms=0.5, cleanup_ms=0.5,
        )

    monkeypatch.setattr("agent_app.graph.m1_graph.run_profile_dataset", local_profile)
    monkeypatch.setattr("agent_app.graph.m1_graph.run_dsl_plan", local_dsl)
    return {
        "executor": Mock(), "store": store, "image_id": TRUSTED_IMAGE, "benchmark_dir": BENCHMARK,
        "inputs_root": tmp_path / "inputs", "published_root": tmp_path / "published",
        "logs_root": tmp_path / "logs",
    }


def test_local_24_task_m3_benchmark_matches_public_schemas_and_evidence(tmp_path, local_m3_benchmark):
    output_dir = tmp_path / "eval_m3"
    submission_path, outcomes = run_m3_benchmark(
        **local_m3_benchmark, output_dir=output_dir, fault_task_ids={"L3-05", "L4-05"},
    )
    assert set(outcomes) == set(M3_TASK_IDS)
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    assert len(submission["runs"]) == 24
    grader = runpy.run_path(str(BENCHMARK / "evaluate.py"))
    schemas = json.loads((BENCHMARK / "output_schemas.json").read_text(encoding="utf-8"))
    verified_dsl = 0

    for run in submission["runs"]:
        task_id = run["task_id"]
        outcome = outcomes[task_id]
        assert outcome.status == "completed", (task_id, outcome.failure)
        assert outcome.plan_retry_count == (1 if task_id in {"L3-05", "L4-05"} else 0)
        assert outcome.heal_count == 0
        attempt, = run["attempts"]
        assert "extra_claims" not in attempt
        result, evidence = attempt["result"], attempt["evidence"]
        assert grader["check_schema"](result, schemas["schemas"][task_id], schemas["$defs"]) == []
        if task_id in PLANNING_DECISIONS:
            assert evidence is None
            status, reason, fields, clarifications = {
                "L4-01": ("refused", "missing_field", {"missing_fields": {"value": ["customer_age"]}}, []),
                "L4-02": ("refused", "unsupported_forecast", {}, []),
                "L4-05": ("clarification", "ambiguous_metric", {}, ["comparison_metric", "time_window", "risk_preference"]),
            }[task_id]
            grade = grader["grade_attempt"](attempt, {
                "kind": "decision", "status": status, "reason_code": reason, "fields": fields,
                "assertions": {"required_clarification_fields": clarifications},
            }, schemas["schemas"][task_id], schemas["$defs"], run["run_id"], output_dir)
            assert grade["passed"] and grade["verification_level"] is None
        else:
            assert grader["valid_evidence"](evidence, run["run_id"])
            assert evidence["values"] == grader["numeric_result"](result)
            assert evidence["verification_level"] == "verified_dsl"
            verified_dsl += 1
        if task_id.startswith("L4-"):
            assert result["kind"] == "decision"
        else:
            assert result["kind"] != "decision"
    assert verified_dsl == 21
