"""Exercise RFC 6 traces, model accounting, and paired evaluations without Docker."""

import json
import runpy
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from typing import get_args
from unittest.mock import Mock

import pytest

from agent_app import eval_route_b
from agent_app.budget import (
    BudgetConfig, BudgetExhaustedError, BudgetGuard, DeliveryUncertainError, ModelCallMetadata, ModelPrice,
    TransportRetryableError, compute_cost_usd, consume_model_usage, estimate_tokens_upper_bound, get_model_metadata,
)
from agent_app.graph.m1_graph import run_m1_graph
from agent_app.graph.trace import TraceWriter, audit_failure_category, finite_cost
from agent_app.eval_adapter import M3_TASK_IDS, _usage_summary, build_run_entry, run_m3_benchmark, run_m3_paired_benchmark
from agent_app.planner.fixtures import L1FixturePlanner
from agent_app.planner.python_fixtures import ScriptedCodegenProvider
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox.profile_runner import ProfileRunResult
from agent_app.schemas import CodegenIn, FailureCode, HealIn, PlanIn, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv

from test_graph_and_eval_adapter import TRACE_KEYS, local_runner
from test_m3_boundaries_and_eval import local_m3_benchmark
from test_m3_route_b import (
    APPROVALS, ENTRYPOINT, IMAGE, KEY_ERROR, RUNTIME, FixedPlanner, LocalExecutor, intent, scalar_candidate, scenario,
)


def _read_trace(outcome):
    events = [json.loads(line) for line in outcome.trace_path.read_text(encoding="utf-8").splitlines()]
    assert all(event.keys() == TRACE_KEYS for event in events)
    return events


def _exit(events, state):
    return next(event for event in events if event["state"] == state and event["event"] == "exit")


def _assert_container(event):
    assert event["container_triggered"] and event["container_id"]
    assert event["container_exit_code"] == 0
    assert (event["oom"], event["timeout"], event["cleanup_confirmed"], event["log_truncated"]) == (
        False, False, True, False,
    )
    assert event["image_digest"].startswith("sha256:") and event["policy_version"] == "m1"
    for key in ("container_start_ms", "python_import_ms", "exec_ms", "collect_ms", "cleanup_ms"):
        assert event[key] >= 0


def _assert_publication(store, outcome, events, verification_level):
    verify = _exit(events, "VERIFY")
    terminal = events[-1]
    expected_artifacts = [
        {key: row[key] for key in ("name", "size_bytes", "sha256")}
        for row in store.list_artifacts(outcome.run_id)
    ]
    assert expected_artifacts
    for event in (verify, terminal):
        assert event["verification_level"] == verification_level
        assert event["artifacts"] == expected_artifacts
        assert event["verify_ms"] >= 0
        assert event["audit_failure_category"] is None
    assert verify["model_ms"] is None and verify["model_call_count"] is None
    assert verify["container_id"] is None and verify["cleanup_confirmed"] is None


def _retail_run(local_runner, tmp_path, provider, **kwargs):
    options, *_ = local_runner
    source = tmp_path / "retail.csv"
    source.write_text(
        "order_id,ingest_seq,order_date,category,region,amount_cny,is_refunded\n"
        "A,1,2025-02-05,stationery,east,20,0\n",
        encoding="utf-8",
    )
    record = ingest_csv(source, options["store"], options["inputs_root"], session_id="test", dataset_id="retail")
    return run_m1_graph(
        **options, session_id="test", question="L1-01", planner=provider, dataset_records=[record], **kwargs,
    ), options["store"]


class _PricedPlanner(L1FixturePlanner):
    def __init__(self, alias="standard", faults=(), **kwargs):
        super().__init__(**kwargs)
        self.alias = alias
        self.faults = iter(faults)
        self.calls = 0

    def model_metadata(self, stage):
        assert stage == "PLAN"
        return ModelCallMetadata("local_priced", self.alias, "prompt_v3", "schema_v2", max_output_tokens=700)

    def propose_plan(self, plan_in, **kwargs):
        self.calls += 1
        if fault := next(self.faults, None):
            raise fault
        return super().propose_plan(plan_in, **kwargs)

    def consume_last_usage(self):
        return 100, 50, "provider"


def test_priced_route_a_trace(local_runner, tmp_path):
    outcome, store = _retail_run(local_runner, tmp_path, _PricedPlanner())
    events = _read_trace(outcome)
    plan = _exit(events, "PLAN")
    assert outcome.status == "completed"
    assert (outcome.input_tokens, outcome.output_tokens, outcome.model_call_count, outcome.usage_source) == (
        100, 50, 1, "provider",
    )
    assert store.get_run_model_usage(outcome.run_id)["cost_usd"] == Decimal("0.00045")
    for event in (plan, events[-1]):
        assert event["model_ms"] >= 0
        assert (event["provider"], event["model_alias"], event["prompt_version"], event["schema_version"]) == (
            "local_priced", "standard", "prompt_v3", "schema_v2",
        )
        assert (event["input_tokens"], event["output_tokens"], event["model_call_count"], event["cost_usd"]) == (
            100, 50, 1, 0.00045,
        )
        assert event["pricing_version"] == "local_pricing_v1" and event["usage_source"] == "provider"
    assert plan["container_id"] is None and plan["python_import_ms"] is None
    assert plan["verify_ms"] is None and plan["artifacts"] is None
    _assert_container(_exit(events, "DSL_RUN"))
    _assert_container(events[-1])
    _assert_publication(store, outcome, events, "verified_dsl")


def test_route_b_trace(scenario, monkeypatch):
    run_container = scenario.executor.run_container

    def execute(*args, **kwargs):
        return replace(
            run_container(*args, **kwargs), cleanup_confirmed=True, python_import_ms=12.0,
            container_start_ms=2.0, exec_ms=3.0, collect_ms=4.0, cleanup_ms=5.0,
        )

    monkeypatch.setattr(scenario.executor, "run_container", execute)
    outcome, _ = scenario.run(intent(), first=KEY_ERROR, heals=[scalar_candidate()])
    events = _read_trace(outcome)
    assert outcome.status == "completed" and outcome.model_call_count == 3
    failed, recovered = [event for event in events if event["state"] == "SANDBOX_RUN" and event["event"] == "exit"]
    assert failed["audit_failure_category"] == "column_or_dtype"
    assert failed["container_exit_code"] == 2 and failed["error_fingerprint"]
    for state in ("PLAN", "CODEGEN", "SELF_HEAL"):
        model = _exit(events, state)
        assert model["model_ms"] >= 0 and model["model_call_count"] == 1
        assert (model["provider"], model["model_alias"], model["prompt_version"], model["schema_version"]) == (
            "offline", "fixture", "offline_v1", "rfc_0_2",
        )
        assert (model["input_tokens"], model["output_tokens"], model["cost_usd"]) == (0, 0, 0.0)
        assert model["usage_source"] == "offline_fixture" and model["pricing_version"] == "offline_v1"
        assert model["container_id"] is None and model["verify_ms"] is None
    _assert_container(recovered)
    _assert_container(events[-1])
    _assert_publication(scenario.store, outcome, events, "sandbox_audited")


def test_audit_failure_categories_cover_entire_failure_contract():
    expected = {
        "INPUT_INVALID": "schema", "DATA_AMBIGUOUS": "schema", "SCHEMA_INVALID": "schema",
        "SYNTAX_ERROR": "syntax", "COLUMN_MISMATCH": "column_or_dtype", "TYPE_ERROR": "column_or_dtype",
        "MISSING_OUTPUT": "missing_output", "INVARIANT_VIOLATION": "invariant_violation",
        "POLICY_DENIED": "policy", "TIMEOUT": "timeout", "RESOURCE_LIMIT": "resource",
        "PROVIDER_ERROR": "provider", "BUDGET_EXHAUSTED": "budget", "INFRA_ERROR": "infra",
        "CANCELLED": "cancelled", "INTERRUPTED": "infra",
    }
    assert {code: audit_failure_category(code) for code in get_args(FailureCode)} == expected
    assert audit_failure_category(None) is None
    assert [finite_cost(value) for value in (Decimal("NaN"), Decimal("Infinity"), Decimal("1e1000"))] == [None] * 3


def test_graph_unknown_pricing_fails_before_dispatch(local_runner, tmp_path):
    provider = _PricedPlanner(alias="unpriced")
    outcome, store = _retail_run(local_runner, tmp_path, provider)
    assert provider.calls == 0
    assert outcome.failure.code == "BUDGET_EXHAUSTED"
    assert store.get_run_model_usage(outcome.run_id)["rows"] == []
    assert _read_trace(outcome)[-1]["audit_failure_category"] == "budget"


def test_graph_rejects_provider_without_pricing_metadata(local_runner, tmp_path):
    provider = Mock(propose_plan=Mock())
    outcome, store = _retail_run(local_runner, tmp_path, provider)
    provider.propose_plan.assert_not_called()
    assert outcome.failure.code == "BUDGET_EXHAUSTED"
    assert store.get_run_model_usage(outcome.run_id)["rows"] == []


def test_graph_uncertain_delivery_is_conservative_and_never_retried(local_runner, tmp_path):
    provider = _PricedPlanner(faults=[DeliveryUncertainError("timeout")])
    outcome, store = _retail_run(local_runner, tmp_path, provider)
    assert provider.calls == outcome.model_call_count == 1
    assert outcome.failure.code == "PROVIDER_ERROR"
    row, = store.get_run_model_usage(outcome.run_id)["rows"]
    assert (row["status"], row["transport_retry"], row["usage_source"], row["billed"]) == (
        "uncertain", 0, "estimated", 1,
    )
    assert row["output_tokens"] == 700 and row["input_tokens"] > 100
    assert Decimal(row["cost_usd"]) == Decimal(row["input_tokens"]) * Decimal("0.0000015") + Decimal("0.0042")
    assert outcome.input_tokens is None and outcome.output_tokens is None and outcome.usage_source == "estimated"
    assert _read_trace(outcome)[-1]["output_tokens"] == 700


def test_graph_model_deadline_records_uncertain_without_waiting_for_provider(local_runner, tmp_path):
    began, allow_return, finished = Event(), Event(), Event()

    class SlowPlanner(_PricedPlanner):
        def propose_plan(self, plan_in, **kwargs):
            began.set()
            try:
                assert allow_return.wait(3)
                return super().propose_plan(plan_in, **kwargs)
            finally:
                finished.set()

    provider = SlowPlanner()
    try:
        outcome, store = _retail_run(
            local_runner, tmp_path, provider, budget_config=BudgetConfig(model_http_timeout_sec=0.1),
        )
        assert began.is_set() and not finished.is_set()
        assert outcome.failure.code == "PROVIDER_ERROR" and outcome.model_call_count == 1
        row, = store.get_run_model_usage(outcome.run_id)["rows"]
        assert (row["status"], row["billed"], row["transport_retry"]) == ("uncertain", 1, 0)
        assert (outcome.input_tokens, outcome.output_tokens) == (None, None)
        assert not store.list_artifacts(outcome.run_id)
    finally:
        allow_return.set()
    assert finished.wait(2)
    assert [r["status"] for r in store.get_run_model_usage(outcome.run_id)["rows"]] == ["uncertain"]


@pytest.mark.parametrize("request_type", [PlanIn, CodegenIn, HealIn])
def test_request_copy_must_finish_before_model_dispatch(local_runner, scenario, tmp_path, monkeypatch, request_type):
    now = monotonic()
    model_copy = request_type.model_copy

    def slow_copy(self, *, update=None, deep=False):
        nonlocal now
        if deep:
            now += 60
        return model_copy(self, update=update, deep=deep)

    monkeypatch.setattr("agent_app.graph.m1_graph.monotonic", lambda: now)
    monkeypatch.setattr(request_type, "model_copy", slow_copy)
    if request_type is PlanIn:
        provider = _PricedPlanner()
        outcome, store = _retail_run(local_runner, tmp_path, provider, global_timeout_ms=30_000)
        assert provider.calls == 0
        expected_stages = []
    else:
        outcome, provider = scenario.run(intent(), first=KEY_ERROR, global_timeout_ms=30_000)
        store = scenario.store
        assert provider.heal_calls == []
        assert outcome.heal_count == 0
        expected_stages = ["PLAN"]
        if request_type is HealIn:
            expected_stages.append("CODEGEN")
        assert len(provider.generate_calls) == int(request_type is HealIn)
    assert outcome.failure.code == "BUDGET_EXHAUSTED"
    assert [row["stage"] for row in store.get_run_model_usage(outcome.run_id)["rows"]] == expected_stages


@pytest.mark.parametrize("plan_retry", [False, True])
def test_graph_model_deadline_cancels_reservation_if_worker_cannot_dispatch(local_runner, tmp_path, monkeypatch, plan_retry):
    now = monotonic()
    workers = 0

    class DelayedWorker(Thread):
        def start(self):
            nonlocal now, workers
            workers += 1
            expired = workers == 1 + int(plan_retry)
            if expired:
                now += 2
            super().start()
            if expired:
                self.join()

    monkeypatch.setattr("agent_app.graph.m1_graph.monotonic", lambda: now)
    monkeypatch.setattr("agent_app.graph.m1_graph.Thread", DelayedWorker)
    provider = _PricedPlanner(fault_task_ids={"L1-01"} if plan_retry else set())
    outcome, store = _retail_run(
        local_runner, tmp_path, provider, budget_config=BudgetConfig(model_http_timeout_sec=1),
    )
    assert outcome.failure.code == "BUDGET_EXHAUSTED"
    assert outcome.plan_retry_count == 0
    assert provider.calls == outcome.model_call_count == int(plan_retry)
    rows = store.get_run_model_usage(outcome.run_id)["rows"]
    assert [(row["status"], row["billed"]) for row in rows] == [("succeeded", 1)] * int(plan_retry)


@pytest.mark.parametrize(
    ("reported", "failure_hint", "limits"),
    [
        ((80, None), None, {}),
        ((None, 40), None, {}),
        ((None, None), None, {}),
        ((6001, None), "Per-call input", {}),
        ((80, 1801), "Per-call output", {}),
        ((2001, 0), "Per-run input", {"max_run_input_tokens": 2000}),
        ((80, 801), "Per-run output", {"max_run_output_tokens": 800}),
        ((2000, 1000), "Per-run cost", {"max_run_cost_usd": Decimal("0.008")}),
    ],
)
def test_graph_distinguishes_reported_tokens_from_estimates(local_runner, tmp_path, reported, failure_hint, limits):
    class ReportingPlanner(_PricedPlanner):
        def consume_last_usage(self):
            return (*reported, "provider")

    outcome, store = _retail_run(local_runner, tmp_path, ReportingPlanner(), budget_config=BudgetConfig(**limits))
    row, = store.get_run_model_usage(outcome.run_id)["rows"]
    assert (row["input_tokens_observed"], row["output_tokens_observed"]) == tuple(v is not None for v in reported)
    for name, value in zip(("input_tokens", "output_tokens"), reported):
        assert row[name] > 0 if value is None else row[name] == value
    assert row["usage_source"] == ("estimated" if None in reported else "provider")
    assert (outcome.input_tokens, outcome.output_tokens) == reported
    assert Decimal(row["cost_usd"]) == compute_cost_usd(
        BudgetConfig().pricing[("local_priced", "standard")], row["input_tokens"], row["output_tokens"],
    )
    if failure_hint is None:
        assert outcome.status == "completed"
    else:
        assert outcome.failure.code == "BUDGET_EXHAUSTED"
        assert failure_hint in outcome.failure.hint
        assert not store.list_artifacts(outcome.run_id)

    entry = build_run_entry(outcome, task_id="L1-01", repeat=1, submission_dir=tmp_path)
    assert (entry["input_tokens"], entry["output_tokens"]) == reported
    summary = _usage_summary([{**entry, "usage_source": outcome.usage_source}])
    for name, value in zip(("input_tokens", "output_tokens"), reported):
        assert summary[f"known_{name}_runs"] == int(value is not None)
        assert summary[f"mean_{name}"] == value


def test_graph_budget_denies_plan_retry_without_counting_it(local_runner, tmp_path):
    planner = _PricedPlanner(fault_task_ids={"L1-01"})
    outcome, _ = _retail_run(
        local_runner, tmp_path, planner, budget_config=BudgetConfig(max_run_calls_dsl=1),
    )
    assert outcome.failure.code == "BUDGET_EXHAUSTED"
    assert planner.calls == outcome.model_call_count == 1
    assert outcome.plan_retry_count == 0
    assert not any(e["event"] == "retry" for e in _read_trace(outcome))


def test_graph_retries_only_one_confirmed_undelivered_attempt(local_runner, tmp_path):
    provider = _PricedPlanner(faults=[TransportRetryableError("connect"), TransportRetryableError("connect")])
    outcome, store = _retail_run(local_runner, tmp_path, provider)
    assert provider.calls == outcome.model_call_count == 2
    assert outcome.failure.code == "PROVIDER_ERROR"
    rows = store.get_run_model_usage(outcome.run_id)["rows"]
    assert [(row["status"], row["transport_retry"], row["billed"]) for row in rows] == [
        ("failed", 0, 0), ("failed", 1, 0),
    ]
    assert [event["reason_code"] for event in _read_trace(outcome) if event["event"] == "retry"] == [
        "PROVIDER_ERROR",
    ]


@pytest.mark.parametrize("transport_retry", [False, True])
def test_model_retry_cancels_reservation_if_trace_uses_remaining_time(local_runner, tmp_path, monkeypatch, transport_retry):
    provider = (_PricedPlanner(faults=[TransportRetryableError("connect")]) if transport_retry
                else _PricedPlanner(fault_task_ids={"L1-01"}))
    now = 100.0
    write = TraceWriter.write

    def slow_retry_trace(self, **event):
        nonlocal now
        result = write(self, **event)
        if event["state"] == "PLAN" and event["event"] == "retry":
            now = 101.1
        return result

    monkeypatch.setattr("agent_app.graph.m1_graph.monotonic", lambda: now)
    monkeypatch.setattr(TraceWriter, "write", slow_retry_trace)
    outcome, store = _retail_run(local_runner, tmp_path, provider, global_timeout_ms=1000)
    assert outcome.failure.code == "BUDGET_EXHAUSTED"
    assert provider.calls == outcome.model_call_count == 1
    assert outcome.plan_retry_count == 0
    assert len(store.get_run_model_usage(outcome.run_id)["rows"]) == 1


@pytest.mark.parametrize("heal_fault", [False, True])
def test_graph_codegen_may_retry_but_heal_never_retries(scenario, heal_fault):
    error = TransportRetryableError("connect")
    provider = Mock(model_metadata=L1FixturePlanner.model_metadata)
    provider.generate_code.side_effect = [KEY_ERROR] if heal_fault else [error, scalar_candidate()]
    provider.heal_code.side_effect = [error] if heal_fault else []
    outcome = run_m1_graph(
        executor=scenario.executor, store=scenario.store, image_id=IMAGE, session_id="session",
        planner=FixedPlanner(intent()), question="Compute a custom statistic", dataset_records=[scenario.record],
        published_root=scenario.root / "published", logs_root=scenario.root / "logs",
        inputs_root=scenario.root / "inputs", codegen=provider, authorized_python_approvals=APPROVALS,
    )
    usage = scenario.store.get_run_model_usage(outcome.run_id)
    assert usage["transport_retries"] == (0 if heal_fault else 1)
    if heal_fault:
        assert provider.generate_code.call_count == provider.heal_code.call_count == 1
        assert outcome.failure.code == "PROVIDER_ERROR" and outcome.heal_count == 1
    else:
        assert provider.generate_code.call_count == 2 and provider.heal_code.call_count == 0
        assert outcome.status == "completed" and outcome.heal_count == 0


def test_graph_budget_denies_heal_without_adding_attempt(scenario):
    outcome, provider = scenario.run(intent(), first=KEY_ERROR, budget_config=BudgetConfig(max_run_calls_python=2))
    assert outcome.failure.code == "BUDGET_EXHAUSTED"
    assert outcome.model_call_count == 2 and outcome.heal_count == 0
    assert len(outcome.attempts) == 1 and provider.heal_calls == []
    assert len(build_run_entry(outcome, task_id="RB-X", repeat=1, submission_dir=scenario.root)["attempts"]) == 1
    assert not any(e["event"] == "retry" for e in _read_trace(outcome))


def test_graph_interrupts_heal_and_records_terminal_on_same_run(scenario, monkeypatch):
    monkeypatch.setattr(ScriptedCodegenProvider, "heal_code", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        scenario.run(intent(), first=KEY_ERROR, run_id="run_heal_interrupt")

    trace, = (scenario.root / "logs").glob("*.jsonl")
    event = json.loads(trace.read_text(encoding="utf-8").splitlines()[-1])
    row = scenario.store.get_run("run_heal_interrupt")
    assert (event["state"], event["event"], event["heal_count"]) == ("SELF_HEAL", "terminal", 1)
    assert event["reason_code"] == row["error_code"] == "CANCELLED"
    assert not scenario.store.list_artifacts("run_heal_interrupt")


OFFLINE = ModelCallMetadata("offline", "fixture", "offline_v1", "rfc_0_2")
PRICED = ModelCallMetadata("local_priced", "standard", "prompt_v1", "schema_v1")


@pytest.fixture
def store(tmp_path):
    store = RunStore(tmp_path / "usage.sqlite")
    store.init_db()
    store.init_db()
    return store


def reserve(guard, metadata=OFFLINE, *, stage="PLAN", route=None, input_tokens=1, **kwargs):
    return guard.reserve_call(
        stage=stage, route=route, metadata=metadata, estimated_input_tokens=input_tokens, **kwargs,
    )


def record(guard, metadata=OFFLINE, *, stage="PLAN", route=None, input_tokens=1, status="succeeded", **kwargs):
    reservation = reserve(guard, metadata, stage=stage, route=route, input_tokens=input_tokens, **kwargs)
    usage = guard.finalize_call(reservation, metadata=metadata, status=status)
    guard.check_after_request(usage)
    return usage


@pytest.mark.parametrize(("stage", "metadata", "input_tokens", "hint"), [
    ("SYNTHESIZE", OFFLINE, 1, "SYNTHESIZE forbids"),
    ("PLAN", replace(PRICED, model_alias="unknown"), 1, "Unknown model pricing"),
    ("PLAN", OFFLINE, 6_001, "Per-call input"),
    ("PLAN", replace(OFFLINE, max_output_tokens=1_801), 1, "Per-call output"),
])
def test_budget_rejects_before_recording(store, stage, metadata, input_tokens, hint):
    guard = BudgetGuard(store, run_id="run")
    with pytest.raises(BudgetExhaustedError, match=hint) as error:
        reserve(guard, metadata, stage=stage, input_tokens=input_tokens)
    assert error.value.code == "BUDGET_EXHAUSTED"
    assert store.get_run_model_usage("run")["call_count"] == 0


@pytest.mark.parametrize(("route", "cap"), [(None, 4), ("dsl", 4), ("python", 7)])
def test_run_call_caps(store, route, cap):
    guard = BudgetGuard(store, run_id="run")
    for _ in range(cap):
        record(guard, route=route)
    with pytest.raises(BudgetExhaustedError, match="Per-run model call"):
        reserve(guard, route=route)


def test_run_input_and_output_caps(store):
    guard = BudgetGuard(store, run_id="run")
    for _ in range(4):
        record(guard, replace(OFFLINE, input_tokens=6_000, max_output_tokens=1_500, output_tokens=1_500),
               route="python", input_tokens=6_000)
    with pytest.raises(BudgetExhaustedError, match="Per-run input"):
        reserve(guard, route="python")
    with pytest.raises(BudgetExhaustedError, match="Per-run output"):
        reserve(guard, route="python", input_tokens=0)
    record(guard, replace(OFFLINE, max_output_tokens=0), route="python", input_tokens=0)


@pytest.mark.parametrize("stage", ["PLAN", "CODEGEN"])
def test_shared_transport_retry_and_single_call_per_heal_round(store, stage):
    guard = BudgetGuard(store, run_id="run")
    record(guard, stage=stage, route="python", is_transport_retry=True)
    other_stage = "PLAN" if stage == "CODEGEN" else "CODEGEN"
    with pytest.raises(BudgetExhaustedError, match="Per-run transport retry"):
        reserve(guard, stage=other_stage, route="python", is_transport_retry=True)
    with pytest.raises(BudgetExhaustedError, match="only allowed for PLAN or CODEGEN"):
        reserve(guard, stage="SELF_HEAL", route="python", is_transport_retry=True)
    record(guard, stage="SELF_HEAL", route="python", attempt=1)
    with pytest.raises(BudgetExhaustedError, match="one model call per round"):
        reserve(guard, stage="SELF_HEAL", route="python", attempt=1)
    record(guard, stage="SELF_HEAL", route="python", attempt=2)
    stats = store.get_run_model_usage("run")
    assert stats["transport_retries"] == 1
    assert stats["heal_round_calls"] == {1: 1, 2: 1}


def test_run_cost_uses_requested_upper_bound(store):
    config = BudgetConfig(pricing={(PRICED.provider, PRICED.model_alias): ModelPrice("test", Decimal(10), Decimal(0))})
    guard = BudgetGuard(store, run_id="run", config=config)
    assert record(guard, PRICED, input_tokens=5_000).cost_usd == Decimal("0.05")
    with pytest.raises(BudgetExhaustedError, match="Per-run cost"):
        reserve(guard, PRICED, input_tokens=5_001)
    assert record(guard, PRICED, input_tokens=5_000).cost_usd == Decimal("0.05")
    assert store.get_run_model_usage("run")["cost_usd"] == Decimal("0.10")


@pytest.mark.parametrize(("calls", "cost", "hint"), [
    (3, Decimal("1.00"), "UTC daily model call"),
    (100, Decimal("0.03"), "UTC daily cost"),
])
def test_utc_daily_limits_count_all_billed_statuses_and_reset(store, calls, cost, hint):
    local_zone = timezone(timedelta(hours=8))
    now = datetime(2026, 6, 2, 7, 59, tzinfo=local_zone)
    config = BudgetConfig(daily_max_calls=calls, daily_max_cost_usd=cost)
    for number, status in enumerate(("succeeded", "failed", "uncertain")):
        guard = BudgetGuard(store, run_id=f"past-{number}", config=config, clock=lambda: now)
        record(guard, replace(PRICED, max_output_tokens=100), input_tokens=6_000, status=status)
    record(BudgetGuard(store, run_id="offline", config=config, clock=lambda: now))
    assert store.get_daily_model_usage("2026-06-01") == (3, Decimal("0.0288"))
    assert store.get_daily_model_usage("2026-06-01", billed_only=False) == (4, Decimal("0.0288"))

    guard = BudgetGuard(store, run_id="current", config=config, clock=lambda: now)
    with pytest.raises(BudgetExhaustedError, match=hint):
        reserve(guard, PRICED)
    assert store.get_daily_model_usage("2026-06-02") == (0, Decimal(0))
    now += timedelta(minutes=1)
    record(guard, PRICED)
    assert store.get_daily_model_usage("2026-06-02")[0] == 1
    row, = store.get_run_model_usage("current")["rows"]
    assert datetime.fromisoformat(row["created_at_utc"]).tzinfo == UTC


def test_opt_in_counts_unbilled_toward_daily_budget(store):
    config = BudgetConfig(daily_max_calls=1, enforce_daily_for_unbilled=True)
    guard = BudgetGuard(store, run_id="run", config=config)
    record(guard)
    with pytest.raises(BudgetExhaustedError, match="UTC daily model call"):
        reserve(guard)


def test_request_crossing_midnight_counts_against_admitted_utc_day(store):
    now = datetime(2026, 6, 1, 23, 59, tzinfo=UTC)
    guard = BudgetGuard(store, run_id="run", clock=lambda: now, config=BudgetConfig(daily_max_calls=1))
    reservation = reserve(guard, PRICED)
    now += timedelta(minutes=1)
    guard.finalize_call(reservation)
    record(guard, PRICED)
    assert store.get_daily_model_usage("2026-06-01")[0] == 1
    assert store.get_daily_model_usage("2026-06-02")[0] == 1


def test_usage_sources_upper_bounds_and_exact_decimal_storage(store):
    guard = BudgetGuard(store, run_id="run")
    provider = record(guard, replace(PRICED, input_tokens=12, output_tokens=3), input_tokens=500)
    estimated = record(guard, PRICED, input_tokens=500)
    uncertain = record(guard, replace(PRICED, input_tokens=1, output_tokens=1), input_tokens=500, status="uncertain")
    offline = record(guard, replace(OFFLINE, input_tokens=3, output_tokens=0))
    assert (provider.input_tokens, provider.output_tokens, provider.usage_source) == (12, 3, "provider")
    assert (estimated.input_tokens, estimated.output_tokens, estimated.usage_source) == (500, 1_800, "estimated")
    assert (uncertain.input_tokens, uncertain.output_tokens, uncertain.usage_source) == (500, 1_800, "estimated")
    assert (offline.input_tokens, offline.output_tokens, offline.usage_source) == (3, 0, "offline_fixture")
    stats = store.get_run_model_usage("run")
    assert stats["usage_sources"] == ["estimated", "offline_fixture", "provider"]
    assert stats["billed_calls"] == 3
    assert (stats["input_tokens"], stats["output_tokens"]) == (1_015, 3_603)
    assert stats["cost_usd"] == Decimal("0.023136")
    assert [row["cost_usd"] for row in stats["rows"]] == ["0.000036", "0.01155", "0.01155", "0"]


def test_provider_hooks_and_utf8_estimate():
    class Provider:
        @staticmethod
        def model_metadata(stage):
            assert stage == "CODEGEN"
            return PRICED

        @staticmethod
        def consume_last_usage():
            return 74, 13, "provider"

    provider = Provider()
    with pytest.raises(BudgetExhaustedError, match="missing pricing metadata"):
        get_model_metadata(object(), "PLAN")
    assert get_model_metadata(L1FixturePlanner(), "PLAN") == replace(
        OFFLINE, max_output_tokens=0, input_tokens=0, output_tokens=0,
    )
    assert consume_model_usage(provider, get_model_metadata(provider, "CODEGEN")) == replace(
        PRICED, input_tokens=74, output_tokens=13, usage_source="provider",
    )
    assert estimate_tokens_upper_bound("中😀", protocol_overhead=5) == 12
    assert compute_cost_usd(ModelPrice("test", Decimal("1.50"), Decimal("6.00")), 3, 8) == Decimal("0.0000525")


def test_paired_route_b_independent_recovery(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    monkeypatch.syspath_prepend(str(RUNTIME))
    entry = runpy.run_path(str(ENTRYPOINT))["main"]

    class PortfolioExecutor(LocalExecutor):
        def run_container(self, ticket, **options):
            self.root = tmp_path / "executor" / options["run_id"]
            return super().run_container(ticket, **options)

    def local_profile(executor, store_arg, image_id, *, session_id, dataset_id, dataset_version, **kwargs):
        row = store_arg.get_dataset(session_id, dataset_id, dataset_version)
        profile = ProfileOut.model_validate(profile_csv_path(
            Path(row["stored_path"]), dataset_id=dataset_id, profile_id="portfolio_profile",
        ))
        return ProfileRunResult(profile, False, None, False, 0)

    run_graph = eval_route_b.run_m1_graph

    def fixed_duration(**options):
        outcome = run_graph(**options)
        return replace(outcome, elapsed_ms=10 + 5 * outcome.heal_count)

    monkeypatch.setattr("agent_app.graph.m1_graph.run_profile_dataset", local_profile)
    monkeypatch.setattr(eval_route_b, "run_m1_graph", fixed_duration)
    report_path, report = eval_route_b.run_route_b_paired_eval(
        executor=PortfolioExecutor(store, tmp_path, entry, []), store=store, image_id=IMAGE,
        output_dir=tmp_path / "reports", inputs_root=tmp_path / "inputs",
        published_root=tmp_path / "published", logs_root=tmp_path / "logs",
    )

    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert report["denominator"] == {"independent_of_24_task_benchmark": True, "scenarios": 6, "repeats": 1, "n": 6}
    off, on = (report["variants"][variant] for variant in ("self_heal_off", "self_heal_on"))
    assert off["pass_at_1"] == off["pass_at_3"] == on["pass_at_1"] == {"passed": 1, "rate": 1 / 6}
    assert on["pass_at_3"] == {"passed": 4, "rate": 4 / 6}
    assert on["recovery_rate"] == {"recovered": 3, "total": 4, "rate": 0.75}
    assert off["recovery_rate"] == {"recovered": 0, "total": 4, "rate": 0.0}
    assert on["average_heals"] == 5 / 6
    runs = {run["scenario_id"]: run for run in on["runs"]}
    assert [run["first_pass_attempt"] for run in runs.values()] == [1, 2, 2, 3, None, None]
    assert [attempt["reason_code"] for attempt in runs["RB-04"]["attempt_history"]] == [
        "COLUMN_MISMATCH", "INVARIANT_VIOLATION", None,
    ]
    duplicate = runs["RB-05"]
    assert duplicate["heal_count"] == 1 and duplicate["artifacts"] == []
    assert len({attempt["error_fingerprint"] for attempt in duplicate["attempt_history"]}) == 1
    assert runs["RB-06"]["heal_count"] == 0 and runs["RB-06"]["reason_code"] == "RESOURCE_LIMIT"
    assert runs["RB-06"]["artifacts"] == []
    for variant in (off, on):
        assert variant["numeric_hallucination"]["tasks"]["rate"] == variant["numeric_hallucination"]["claims"]["rate"] == 0
        assert variant["tokens_and_cost"]["usage_source"] == "offline_fixture"
        for run in variant["runs"]:
            assert len(run["attempts"]) == run["heal_count"] + 1
            if run["first_pass_attempt"]:
                assert run["verification_level"] == "sandbox_audited" and run["disclosure_present"]
    assert report["paired_deltas"] == {
        "pass_at_3_pp_delta": 50.0, "recovery_rate_pp_delta": 75.0,
        "mean_elapsed_ms_delta": pytest.approx(25 / 6),
        "mean_input_tokens_delta": 0, "mean_output_tokens_delta": 0, "mean_cost_usd_delta": 0,
    }


def test_paired_m3_benchmark_uses_official_grader(tmp_path, local_m3_benchmark):
    report_path, report = run_m3_paired_benchmark(
        **local_m3_benchmark, output_dir=tmp_path / "paired", repeats=1,
    )
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    off, on = (report["variants"][variant] for variant in ("plan_retry_off", "plan_retry_on"))
    assert off["pass_at_1"] == {"passed": 22, "rate": 22 / 24}
    assert on["pass_at_1"] == {"passed": 24, "rate": 1.0}
    assert report["paired_deltas"] == {
        "pass_at_1_pp_delta": 100 * 2 / 24, "mean_input_tokens_delta": 0.0,
        "mean_output_tokens_delta": 0.0, "mean_cost_usd_delta": 0.0,
    }
    assert [off["by_level"][level]["pass_at_1"]["passed"] for level in ("L1", "L2", "L3", "L4")] == [6, 6, 5, 5]
    assert {level["n"] for level in on["by_level"].values()} == {6}
    assert {level["pass_at_1"]["passed"] for level in on["by_level"].values()} == {6}
    assert {run["task_id"] for run in off["runs"] if run["first_pass_attempt"] is None} == {"L3-06", "L4-04"}
    for variant, containers in ((off, 19), (on, 21)):
        official = json.loads(Path(variant["official_report_path"]).read_text(encoding="utf-8"))
        assert official["summary"]["pass_at_1"] == variant["pass_at_1"]
        assert variant["heal_count_is_zero"]
        assert variant["verification_levels"] == {"verified_dsl": containers, "sandbox_audited": 0}
        assert variant["latency_ms"]["container_triggered"]["n"] == containers
        assert variant["latency_ms"]["no_container"]["n"] == 24 - containers
        assert variant["latency_ms"]["container_triggered"]["p95_ms"] is not None
        assert variant["latency_ms"]["no_container"]["p95_ms"] is not None
        assert not variant["formal_latency"]
        assert all(run["heal_count"] == 0 for run in variant["runs"])
        assert {run["task_id"] for run in variant["runs"]} == set(M3_TASK_IDS)


def test_m3_benchmark_submits_every_repetition(tmp_path, local_m3_benchmark):
    path, outcomes = run_m3_benchmark(
        **local_m3_benchmark, output_dir=tmp_path / "repeated", repeats=2, max_plan_retries=0,
        fault_task_ids={"L3-06"},
    )
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    assert len(runs) == len({run["run_id"] for run in runs}) == 48
    assert [(run["repeat"], run["task_id"]) for run in runs] == [
        (repeat, task_id) for repeat in (1, 2) for task_id in M3_TASK_IDS
    ]
    assert all(run["attempts"][0]["result"] is None for run in runs if run["task_id"] == "L3-06")
    assert runs[-1]["run_id"] == outcomes[M3_TASK_IDS[-1]].run_id
