import json
import runpy
import shutil
import struct
import zlib
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_app import eval_adapter
from agent_app.dsl.validator import PlanValidationError
from agent_app.eval_adapter import (
    L1_TASK_IDS, M2_TASK_IDS, build_attempt_from_bundle, build_run_entry, build_submission,
    extract_extra_claims, numeric_result, run_l1_benchmark, run_m2_benchmark,
)
from agent_app.graph import m1_graph
from agent_app.planner.fixtures import L1FixturePlanner
from agent_app.planner.service import plan_with_retries
from agent_app.runtime_core import dsl_engine
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox import dsl_runner
from agent_app.sandbox.collector import collect_outputs
from agent_app.sandbox.executor import RunResult, SandboxExecutor, SandboxInfraError
from agent_app.sandbox.profile_runner import ProfileExecutionError, ProfileRunResult
from agent_app.schemas import AnswerBlock, PlanOut, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import IntakeError, ingest_csv
from agent_app.verify import verifier


BENCHMARK = Path(__file__).resolve().parents[2] / "benchmark"
IMAGE_ID = "sha256:" + "b" * 64
TRACE_KEYS = {
    "trace_id", "run_id", "event_seq", "state", "event", "status", "attempt", "plan_retry_count",
    "heal_count", "reason_code", "error_fingerprint", "route", "verification_level", "started_at_utc",
    "duration_ms", "model_ms", "container_start_ms", "python_import_ms", "exec_ms", "collect_ms",
    "verify_ms", "cleanup_ms", "provider", "model_alias", "prompt_version", "schema_version",
    "input_tokens", "output_tokens", "usage_source", "model_call_count", "cost_usd", "pricing_version",
    "container_id", "container_triggered", "image_digest", "policy_version", "container_exit_code",
    "oom", "timeout", "cleanup_confirmed", "log_truncated", "artifacts", "audit_failure_category",
}


def _render_test_png(_plot, path):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\0\0"))
        + chunk(b"IEND", b"")
    )


@pytest.fixture
def local_runner(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs.sqlite")
    store.init_db()

    def profile(_executor, store, _image_id, *, session_id, dataset_id, dataset_version, **_kwargs):
        row = store.get_dataset(session_id, dataset_id, dataset_version)
        profile = ProfileOut.model_validate(profile_csv_path(
            Path(row["stored_path"]), dataset_id=dataset_id, profile_id="prof_test",
        ))
        return ProfileRunResult(profile, False, "run_profile", True, 0.0)

    def execute(ticket, *, run_id, inputs, session_id, **_kwargs):
        assert ticket["run_id"] == run_id
        workspace = tmp_path / run_id
        input_dir, out_dir = workspace / "in", workspace / "out"
        input_dir.mkdir(parents=True)
        out_dir.mkdir()
        for name, data in inputs.items():
            (input_dir / name).write_bytes(data)
        store.create_run(run_id, session_id=session_id)
        dsl_engine.execute_dsl_job(ticket, input_dir, out_dir)
        return RunResult(
            run_id, IMAGE_ID, container_id="container_dsl", exit_code=0,
            outputs=collect_outputs(out_dir, workspace), cleanup_confirmed=True, python_import_ms=6.5,
            container_start_ms=2.0, exec_ms=3.0, collect_ms=4.0, cleanup_ms=5.0,
        )

    profile_mock = Mock(side_effect=profile)
    dsl_mock = Mock(wraps=m1_graph.run_dsl_plan)
    monkeypatch.setattr(m1_graph, "run_profile_dataset", profile_mock)
    monkeypatch.setattr(m1_graph, "run_dsl_plan", dsl_mock)
    monkeypatch.setattr(dsl_engine, "_render_bar", _render_test_png)
    executor = Mock(spec=SandboxExecutor)
    executor.run_container.side_effect = execute
    options = dict(
        executor=executor, store=store, image_id=IMAGE_ID, inputs_root=tmp_path / "inputs",
        published_root=tmp_path / "published", logs_root=tmp_path / "logs",
    )
    return options, profile_mock, dsl_mock


@pytest.mark.parametrize(
    ("mode", "retry_count", "dsl_runs", "entered", "failure_code"),
    [
        ("happy", 0, 1, ["PROFILE", "PLAN", "DSL_RUN", "VERIFY", "SYNTHESIZE"], None),
        ("retry", 1, 1, ["PROFILE", "PLAN", "PLAN", "DSL_RUN", "VERIFY", "SYNTHESIZE"], None),
        ("invalid", 2, 0, ["PROFILE", "PLAN", "PLAN", "PLAN"], "COLUMN_MISMATCH"),
        ("budget", 0, 0, ["PROFILE"], "BUDGET_EXHAUSTED"),
    ],
)
def test_graph_edges_and_trace(local_runner, tmp_path, mode, retry_count, dsl_runs, entered, failure_code):
    options, profile_mock, dsl_mock = local_runner
    source = tmp_path / "retail.csv"
    private_cell = "这行的原始单元格"
    source.write_text(
        f"order_id,ingest_seq,order_date,category,region,amount_cny,is_refunded\n"
        f"{private_cell},1,2025-02-05,文具,华东,20,0\n",
        encoding="utf-8",
    )
    record = ingest_csv(source, options["store"], options["inputs_root"], session_id="test", dataset_id="retail")
    provider = Mock(wraps=L1FixturePlanner(
        fault_task_ids={"L1-01"} if mode == "retry" else None,
        always_invalid_task_ids={"L1-01"} if mode == "invalid" else None,
    ))
    outcome = m1_graph.run_m1_graph(
        **options, session_id="test", question="L1-01", planner=provider, dataset_records=[record],
        global_timeout_ms=0 if mode == "budget" else 180_000, run_id="run_graph_test",
    )

    assert outcome.plan_retry_count == retry_count
    assert outcome.heal_count == 0
    assert outcome.dsl_run_count == dsl_mock.call_count == options["executor"].run_container.call_count == dsl_runs
    assert profile_mock.call_count == (mode != "budget")
    assert outcome.container_triggered is (mode != "budget")
    calls = provider.propose_plan.call_args_list
    assert [call.kwargs["retry_index"] for call in calls] == list(range(entered.count("PLAN")))
    assert [call.args[0].ctx.plan_retry_count for call in calls] == list(range(entered.count("PLAN")))
    assert all(call.kwargs["retry_feedback"] == "COLUMN_MISMATCH: Plan references columns outside the input schema"
               for call in calls[1:])

    trace = outcome.trace_path.read_text(encoding="utf-8")
    assert private_cell not in trace and str(tmp_path) not in trace and "c99" not in trace
    events = [json.loads(line) for line in trace.splitlines()]
    assert [event["event_seq"] for event in events] == list(range(1, len(events) + 1))
    assert all(event.keys() == TRACE_KEYS for event in events)
    assert all(event["run_id"] == outcome.run_id and event["trace_id"] == outcome.trace_id for event in events)
    assert all(datetime.fromisoformat(event["started_at_utc"]).utcoffset().total_seconds() == 0 for event in events)
    assert all(event["heal_count"] == 0 and event["attempt"] == 1 for event in events)
    assert [event["state"] for event in events if event["event"] == "enter"] == entered
    assert [event["plan_retry_count"] for event in events if event["event"] == "retry"] == list(range(1, retry_count + 1))
    terminal = events[-1]
    assert terminal["event"] == "terminal"
    assert terminal["reason_code"] == failure_code
    assert terminal["duration_ms"] == outcome.elapsed_ms
    if failure_code:
        assert outcome.status == terminal["status"] == "failed"
        assert outcome.failure.code == failure_code
        assert outcome.bundle is None and outcome.answer is None
        run = options["store"].get_run(outcome.run_id)
        assert run["status"] == "FAILED"
        assert run["error_code"] == failure_code and run["error_hint"] == outcome.failure.hint
        assert run["attempt"] == 1 and run["session_id"] == "test"
        assert run["finished_at_utc"] == run["updated_at_utc"] == run["created_at_utc"]
        entry = build_run_entry(outcome, task_id="L1-01", repeat=1, submission_dir=tmp_path)
        assert entry["attempts"] == [{"result": None, "evidence": None}]
    else:
        assert outcome.status == terminal["status"] == "completed"
        assert terminal["verification_level"] == "verified_dsl"
        assert terminal["image_digest"] == IMAGE_ID
        assert outcome.failure is None and outcome.answer.status == "completed"
        assert outcome.bundle.run_id == outcome.bundle.manifest.run_id == outcome.run_id == "run_graph_test"
        assert options["store"].get_run(outcome.run_id)["status"] == "SUCCEEDED"


@pytest.fixture
def graph_args(local_runner):
    options, _, _ = local_runner
    record = ingest_csv(
        BENCHMARK / "data" / "retail_orders.csv", options["store"], options["inputs_root"],
        session_id="test", dataset_id="retail_orders",
    )
    return dict(
        **options, session_id="test", question="L1-01", dataset_records=[record],
        planner=Mock(wraps=L1FixturePlanner()), run_id="run_budget_test",
    )


@pytest.mark.parametrize("approved", [False, True])
def test_graph_and_planner_enforce_period_end_override_authorization(local_runner, tmp_path, approved):
    options, _, _ = local_runner
    records = []
    for dataset_id, csv in [
        ("observations", "key,date\na,2025-01-02\n"),
        ("financial", "key,period_end,published_at,value\na,2025-01-01,2025-01-03,7\n"),
    ]:
        path = tmp_path / f"{dataset_id}.csv"
        path.write_text(csv, encoding="utf-8")
        records.append(ingest_csv(
            path, options["store"], options["inputs_root"], session_id="test", dataset_id=dataset_id,
        ))
    proposal = PlanOut.model_validate({
        "route": "dsl", "boundary": None,
        "steps": [{
            "id": "aligned", "op": "align", "inputs": ["observations", "financial"], "columns": ["c04"],
            "options": {"alignment": {
                "mode": "asof_backward", "left_keys": ["c01"], "right_keys": ["c01"],
                "left_time": "c02", "right_time": "c02", "tolerance_calendar_days": 1,
                "keep_unmatched": True, "period_end_override_id": "review_approved",
            }},
        }],
        "result": {
            "kind": "table", "source": "aligned", "key_columns": ["key"], "order_by": [], "chart": None,
            "fields": [
                {"field": "key", "source_field": "c01", "type": "string", "unit": None, "nullable": False},
                {"field": "value", "source_field": "right__c04", "type": "integer", "unit": None, "nullable": True},
            ],
        },
    })
    planner = Mock()
    planner.propose_plan.return_value = proposal
    authorization = {"authorized_period_end_overrides": frozenset({"review_approved"})} if approved else {}
    outcome = m1_graph.run_m1_graph(
        **options, session_id="test", question="Join observations to financial data", planner=planner,
        dataset_records=records, max_plan_retries=0, **authorization,
    )
    plan_in = planner.propose_plan.call_args.args[0]
    profiles = {
        record.dataset_id: ProfileOut.model_validate(
            profile_csv_path(record.stored_path, dataset_id=record.dataset_id, profile_id="prof_test")
        ) for record in records
    }
    if approved:
        assert outcome.status == "completed"
        assert outcome.bundle.table_data["rows"] == [{"key": "a", "value": 7}]
        assert outcome.bundle.manifest.basis_card.warning_codes == ["look_ahead_override"]
        planning = plan_with_retries(planner, plan_in, profiles=profiles, max_retries=0, **authorization)
        assert planning.validated.basis_card.warning_codes == ["look_ahead_override"]
    else:
        assert outcome.failure.code == "POLICY_DENIED"
        assert outcome.dsl_run_count == 0
        with pytest.raises(PlanValidationError) as exc:
            plan_with_retries(planner, plan_in, profiles=profiles, max_retries=0)
        assert exc.value.code == "POLICY_DENIED"


@pytest.mark.parametrize(
    "expired_at", ["intake", "before_verify", "during_verify", "after_publish", "synthesize", "synthesize_error"],
)
def test_graph_budget_covers_intake_through_synthesis(graph_args, monkeypatch, expired_at):
    now = 181.0 if expired_at == "intake" else 1.0
    monkeypatch.setattr(m1_graph, "monotonic", lambda: now)
    monkeypatch.setattr(dsl_runner, "monotonic", lambda: now)

    def expire_after(operation):
        def call(*args, **kwargs):
            nonlocal now
            try:
                return operation(*args, **kwargs)
            finally:
                now = 181.0
        return call

    if expired_at == "before_verify":
        monkeypatch.setattr(m1_graph, "run_dsl_plan", expire_after(m1_graph.run_dsl_plan))
    elif expired_at == "during_verify":
        monkeypatch.setattr(verifier, "_audit_manifest", expire_after(verifier._audit_manifest))
        publish = Mock(wraps=verifier._publish_files)
        monkeypatch.setattr(verifier, "_publish_files", publish)
    elif expired_at == "after_publish":
        monkeypatch.setattr(m1_graph, "verify_and_publish", expire_after(m1_graph.verify_and_publish))
    elif expired_at == "synthesize":
        monkeypatch.setattr(m1_graph, "synthesize_answer", expire_after(m1_graph.synthesize_answer))
    elif expired_at == "synthesize_error":
        render = Mock(side_effect=OSError("Artifact could not be read"))
        monkeypatch.setattr(m1_graph, "synthesize_answer", expire_after(render))

    outcome = m1_graph.run_m1_graph(**graph_args, started_monotonic=0.0)

    assert outcome.status == "failed" and outcome.failure.code == "BUDGET_EXHAUSTED"
    assert outcome.bundle is None and outcome.answer is None
    assert outcome.elapsed_ms == 181_000
    assert not (graph_args["published_root"] / outcome.run_id).exists()
    store = graph_args["store"]
    assert not store.list_artifacts(outcome.run_id)
    run = store.get_run(outcome.run_id)
    assert run["status"] == "FAILED" and run["error_code"] == "BUDGET_EXHAUSTED"
    if expired_at == "intake":
        graph_args["planner"].propose_plan.assert_not_called()
    if expired_at == "during_verify":
        publish.assert_not_called()


@pytest.mark.parametrize(
    ("damage", "failure_code", "failure_hint"),
    [
        ("missing_manifest", "INFRA_ERROR", "Could not render the verified answer"),
        ("tampered_manifest", "INVARIANT_VIOLATION", "Published evidence failed verification"),
        ("missing_publication", "INFRA_ERROR", "Could not render the verified answer"),
    ],
)
def test_graph_revokes_publication_on_synthesize_failure(graph_args, monkeypatch, damage, failure_code, failure_hint):
    store = graph_args["store"]
    synthesize_answer = m1_graph.synthesize_answer

    def render(bundle):
        assert store.get_run(bundle.run_id)["status"] == "SUCCEEDED"
        assert store.list_artifacts(bundle.run_id)
        manifest = bundle.published_dir / "manifest.json"
        if damage == "missing_manifest":
            manifest.unlink()
        elif damage == "tampered_manifest":
            manifest.write_bytes(b"tampered")
        else:
            shutil.rmtree(bundle.published_dir)
        return synthesize_answer(bundle)

    monkeypatch.setattr(m1_graph, "synthesize_answer", render)
    outcome = m1_graph.run_m1_graph(**graph_args)

    assert outcome.status == "failed"
    assert outcome.bundle is None and outcome.answer is None
    assert outcome.failure.code == failure_code and outcome.failure.hint == failure_hint
    run = store.get_run(outcome.run_id)
    assert run["status"] == "FAILED" and run["error_code"] == failure_code
    assert store.list_artifacts(outcome.run_id) == []
    assert not (graph_args["published_root"] / outcome.run_id).exists()


@pytest.mark.parametrize(
    ("state", "event", "run_status"),
    [("VERIFY", "enter", "RUNNING"), ("VERIFY", "exit", "SUCCEEDED"), ("SYNTHESIZE", "terminal", "SUCCEEDED")],
)
def test_graph_cleans_up_on_trace_write_error(graph_args, monkeypatch, state, event, run_status):
    store = graph_args["store"]
    run_id = graph_args["run_id"]
    published_dir = graph_args["published_root"] / run_id
    trace_write = m1_graph.TraceWriter.write
    error = OSError("Trace write failed")

    def write(self, **kwargs):
        if (kwargs["state"], kwargs["event"]) == (state, event):
            assert store.get_run(run_id)["status"] == run_status
            assert (published_dir / "replay.json").is_file() == (run_status == "SUCCEEDED")
            raise error
        trace_write(self, **kwargs)

    monkeypatch.setattr(m1_graph.TraceWriter, "write", write)

    with pytest.raises(OSError) as exc:
        m1_graph.run_m1_graph(**graph_args)

    assert exc.value is error
    run = store.get_run(run_id)
    assert run["status"] == "FAILED" and run["error_code"] == "INFRA_ERROR"
    assert store.list_artifacts(run_id) == []
    assert not published_dir.exists()


def test_graph_does_not_count_undispatched_retry(graph_args, monkeypatch):
    now = 1.0
    monkeypatch.setattr(m1_graph, "monotonic", lambda: now)
    trace_write = m1_graph.TraceWriter.write

    def write(self, **kwargs):
        nonlocal now
        trace_write(self, **kwargs)
        if kwargs["state"] == "PLAN" and kwargs["event"] == "exit":
            now = 181.0

    monkeypatch.setattr(m1_graph.TraceWriter, "write", write)
    planner = Mock(wraps=L1FixturePlanner(fault_task_ids={"L1-01"}))
    outcome = m1_graph.run_m1_graph(**{**graph_args, "planner": planner}, started_monotonic=0.0)

    assert outcome.status == "failed" and outcome.failure.code == "BUDGET_EXHAUSTED"
    assert outcome.plan_retry_count == 0
    planner.propose_plan.assert_called_once()
    events = [json.loads(line) for line in outcome.trace_path.read_text(encoding="utf-8").splitlines()]
    assert sum(event["state"] == "PLAN" and event["event"] == "enter" for event in events) == 2
    assert all(event["event"] != "retry" for event in events)


@pytest.mark.parametrize("executor_entered", [False, True])
def test_graph_dsl_metrics_reflect_executor_invocation(graph_args, local_runner, monkeypatch, executor_entered):
    _, profile, _ = local_runner
    get_profile = profile.side_effect
    profile.side_effect = lambda *args, **kwargs: replace(get_profile(*args, **kwargs), container_triggered=False)
    executor = graph_args["executor"]
    if executor_entered:
        executor.run_container.side_effect = SandboxInfraError("INFRA_ERROR", "Executor unavailable")
    else:
        monkeypatch.setattr(graph_args["store"], "get_dataset_version", lambda *_: None)

    outcome = m1_graph.run_m1_graph(**graph_args)

    assert outcome.status == "failed"
    assert outcome.failure.code == ("INFRA_ERROR" if executor_entered else "POLICY_DENIED")
    assert outcome.container_triggered is executor_entered
    assert outcome.dsl_run_count == executor.run_container.call_count == int(executor_entered)


@pytest.mark.parametrize("error_type", [ProfileExecutionError, IntakeError])
def test_graph_preserves_profile_infra_error_after_budget_expiry(graph_args, local_runner, monkeypatch, error_type):
    _, profile, _ = local_runner
    now = 1.0
    monkeypatch.setattr(m1_graph, "monotonic", lambda: now)

    def fail_profile(*args, **kwargs):
        nonlocal now
        now = 181.0
        raise error_type("INFRA_ERROR", "Snapshot could not be read")

    profile.side_effect = fail_profile
    outcome = m1_graph.run_m1_graph(**graph_args, started_monotonic=0.0)

    assert outcome.status == "failed" and outcome.failure.code == "INFRA_ERROR"
    assert outcome.elapsed_ms == 181_000 and outcome.dsl_run_count == 0
    run = graph_args["store"].get_run(outcome.run_id)
    assert run["status"] == "FAILED" and run["error_code"] == outcome.failure.code
    graph_args["planner"].propose_plan.assert_not_called()


@pytest.fixture(scope="module")
def output_contract():
    grader = runpy.run_path(str(BENCHMARK / "evaluate.py"))
    schemas = json.loads((BENCHMARK / "output_schemas.json").read_text(encoding="utf-8"))
    return grader, schemas


def _assert_submission_contract(run, attempt, output, output_contract):
    grader, schemas = output_contract
    result, evidence = attempt["result"], attempt["evidence"]
    schema = schemas["schemas"][run["task_id"]]["oneOf"][0]
    assert grader["check_schema"](result, schema, schemas["$defs"]) == []
    assert grader["valid_evidence"](evidence, run["run_id"])
    assert evidence["values"] == grader["numeric_result"](result)
    assert evidence["table_sha256"] == (grader["canonical_digest"](result["rows"]) if result["kind"] == "table" else None)
    if result["kind"] == "chart":
        assert grader["chart_artifact_valid"](result, evidence, output)
    assert "extra_claims" not in attempt


def test_l1_adapter_evidence_and_artifact_integrity(local_runner, tmp_path, monkeypatch, output_contract):
    options, _, _ = local_runner
    output = tmp_path / "eval"
    clock_calls = []

    def record_intake(*args, **kwargs):
        clock_calls.append("intake")
        return ingest_csv(*args, **kwargs)

    def record_start():
        clock_calls.append("start")
        return m1_graph.monotonic() - 1.0

    monkeypatch.setattr(eval_adapter, "ingest_csv", record_intake)
    monkeypatch.setattr(eval_adapter, "monotonic", record_start)
    submission_path, outcomes = run_l1_benchmark(
        **options, benchmark_dir=BENCHMARK, output_dir=output, fault_task_ids={"L1-01"},
    )
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    assert submission == build_submission(submission["runs"], benchmark_dir=BENCHMARK)
    assert tuple(outcomes) == L1_TASK_IDS
    assert [run["task_id"] for run in submission["runs"]] == list(L1_TASK_IDS)
    assert clock_calls[0] == "start" and clock_calls.count("start") == len(L1_TASK_IDS)
    for run in submission["runs"]:
        task_id = run["task_id"]
        outcome = outcomes[task_id]
        assert outcome.status == "completed", outcome.failure
        assert outcome.elapsed_ms >= 1000
        assert outcome.plan_retry_count == (task_id == "L1-01")
        assert outcome.dsl_run_count == 1 and outcome.heal_count == 0
        assert run["run_id"] == outcome.run_id
        attempt, = run["attempts"]
        assert extract_extra_claims(outcome.answer, attempt["result"], outcome.bundle) == []
        _assert_submission_contract(run, attempt, output, output_contract)
        bundle = replace(outcome.bundle, scalar_fields={}, table_data={}, chart_data={})
        assert build_attempt_from_bundle(bundle, task_id=task_id, submission_dir=output) == attempt

    outcome = outcomes["L1-01"]
    row_count, = outcome.bundle.manifest.metrics
    extra_block = AnswerBlock(
        claim_id="extra",
        text=f"明细 c01、L1-01、2025-01-01、2025Q4。计数 {row_count.canonical_value}.0。额外估算999999元。",
        evidence=[],
    )
    answer = outcome.answer.model_copy(update={"blocks": [*outcome.answer.blocks, extra_block]})
    attempt, = build_run_entry(
        replace(outcome, answer=answer), task_id="L1-01", repeat=1, submission_dir=output,
    )["attempts"]
    assert attempt["extra_claims"] == [
        {"claim_id": "extra", "reason": "invalid_evidence"},
        {"claim_id": "extra", "reason": "unbound_or_mismatched_claim", "value": f"{row_count.canonical_value}.0"},
        {"claim_id": "extra", "reason": "unbound_or_mismatched_claim", "value": "999999"},
    ]
    task_id = "L1-06"
    outcome = outcomes[task_id]
    answer = outcome.answer
    basis, first, second = answer.blocks
    facts = {fact.metric_id: fact.canonical_value for fact in outcome.bundle.manifest.metrics}
    first_value = facts[first.evidence[0].entry_id]
    second_value = facts[second.evidence[0].entry_id]
    assert first_value != second_value
    swapped = [
        first.model_copy(update={"text": first.text.replace(first_value, second_value)}),
        second.model_copy(update={"text": second.text.replace(second_value, first_value)}),
    ]
    assert all(before.text != after.text for before, after in zip((first, second), swapped))
    wrong_unit = [block.model_copy(update={"text": block.text.replace(" CNY", " USD")}) for block in (first, second)]
    cases = {
        "swap and strip evidence": ("invalid_evidence", [
            basis, *(block.model_copy(update={"evidence": []}) for block in swapped),
        ]),
        "swap only": ("unbound_or_mismatched_claim", [basis, *swapped]),
        "alter unit": ("unbound_or_mismatched_claim", [basis, *wrong_unit]),
        "strip evidence only": ("invalid_evidence", [basis, first.model_copy(update={"evidence": []}), second]),
        "forge evidence only": ("invalid_evidence", [basis, first.model_copy(update={
            "evidence": [first.evidence[0].model_copy(update={"entry_id": second.evidence[0].entry_id})],
        }), second]),
        "alter basis number": ("unbound_or_mismatched_claim", [
            basis.model_copy(update={"text": basis.text.replace(" = 0", " = 1")}), first, second,
        ]),
        "strip basis evidence": ("invalid_evidence", [basis.model_copy(update={"evidence": []}), first, second]),
        "missing basis": ("missing_block", [first, second]),
        "missing summary": ("missing_block", [basis, second]),
        "duplicate claim": ("duplicate_block", [basis, first, first, second]),
        "text without numbers": ("text_mismatch", [basis, first.model_copy(update={"text": "Changed label"}), second]),
        "missing answer": ("missing_answer", None),
    }
    for label, (reason, blocks) in cases.items():
        mutated = answer.model_copy(update={"blocks": blocks}) if blocks is not None else None
        attempt, = build_run_entry(
            replace(outcome, answer=mutated), task_id=task_id, repeat=1, submission_dir=output,
        )["attempts"]
        assert reason in {entry["reason"] for entry in attempt["extra_claims"]}, label

    for task_id, filename in (("L1-01", "manifest.json"), ("L1-02", "table.json"), ("L1-03", "chart.png")):
        bundle = outcomes[task_id].bundle
        with (bundle.published_dir / filename).open("ab") as stream:
            stream.write(b"tampered")
        with pytest.raises(ValueError, match="failed its SHA-256 check"):
            build_attempt_from_bundle(bundle, task_id=task_id, submission_dir=output)


def test_numeric_result_escapes_pointers_and_matches_grader():
    result = {
        "artifact": {"bytes": 75}, "units": {"value": "123"},
        "a~/": [True, 0, -1.25, "-1.20", "02", "1e4", float("inf"), float("nan"), {"units": 3}],
    }
    grader = runpy.run_path(str(BENCHMARK / "evaluate.py"))
    assert numeric_result(result) == grader["numeric_result"](result) == {
        "/a~0~1/1": 0, "/a~0~1/2": -1.25, "/a~0~1/3": "-1.20", "/a~0~1/8/units": 3,
    }


def test_m2_benchmark_submits_all_tasks_with_recovered_plans(
    local_runner, tmp_path, monkeypatch, public_benchmark_tasks, output_contract,
):
    options, _, dsl_mock = local_runner
    output = tmp_path / "eval-m2"
    faults = {"L2-01", "L2-06"}
    intake_batches = []

    def start():
        intake_batches.append([])
        return m1_graph.monotonic() - 1.0

    def record_intake(path, *args, **kwargs):
        intake_batches[-1].append(path.name)
        return ingest_csv(path, *args, **kwargs)

    monkeypatch.setattr(eval_adapter, "monotonic", start)
    monkeypatch.setattr(eval_adapter, "ingest_csv", record_intake)
    submission_path, outcomes = run_m2_benchmark(
        **options, benchmark_dir=BENCHMARK, output_dir=output, fault_task_ids=faults,
    )

    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    assert tuple(outcomes) == M2_TASK_IDS
    assert [run["task_id"] for run in submission["runs"]] == list(M2_TASK_IDS)
    assert intake_batches == [public_benchmark_tasks[task_id]["datasets"] for task_id in M2_TASK_IDS]
    assert dsl_mock.call_count == 12

    attempts = {}
    for run in submission["runs"]:
        task_id = run["task_id"]
        outcome = outcomes[task_id]
        assert outcome.status == "completed", (task_id, outcome.failure)
        assert outcome.elapsed_ms >= 1000
        assert outcome.dsl_run_count == 1 and outcome.heal_count == 0
        assert outcome.plan_retry_count == (task_id in faults)
        events = [json.loads(line) for line in outcome.trace_path.read_text(encoding="utf-8").splitlines()]
        assert [event["reason_code"] for event in events if event["event"] == "retry"] == (
            ["COLUMN_MISMATCH"] if task_id in faults else []
        )
        attempt, = run["attempts"]
        _assert_submission_contract(run, attempt, output, output_contract)
        assert extract_extra_claims(outcome.answer, attempt["result"], outcome.bundle) == []
        attempts[task_id] = attempt

    assert attempts["L2-04"]["result"]["units"] == {}
    assert any(
        row["quarter"] is None and row["revenue_cny"] is None
        for row in attempts["L2-06"]["result"]["rows"]
    )
    alignment = outcomes["L2-06"]
    replay = json.loads((alignment.bundle.published_dir / "replay.json").read_text(encoding="utf-8"))
    align_audit, = [entry for entry in replay["step_audit"] if entry["op"] == "align"]
    basis = next(block.text for block in alignment.answer.blocks if block.claim_id == "basis")
    assert f"匹配 {align_audit['matched_rows']}/{align_audit['total_left_rows']}" in basis
    assert f"覆盖率 {align_audit['match_coverage']}" in basis
