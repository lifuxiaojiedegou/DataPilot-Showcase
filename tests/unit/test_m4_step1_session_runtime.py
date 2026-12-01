import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, get_ident

import pytest

from agent_app.budget import offline_model_metadata
from agent_app.graph import m1_graph
from agent_app.interactive import runtime as runtime_module
from agent_app.interactive.runtime import ExecutionSlotBusyError, InteractiveRuntime, PendingClarificationError
from agent_app.interactive.schemas import ClarificationPrompt, ClarificationResponse, RowFollowupRequest
from agent_app.planner.fixtures import _l1_plan
from agent_app.runtime_core.dsl_engine import execute_dsl_job
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox.collector import collect_outputs
from agent_app.sandbox.executor import RunResult
from agent_app.sandbox.profile_runner import ProfileRunResult
from agent_app.schemas import BoundaryPair, ProfileOut, TerminalDecision
from agent_app.storage.db import InterruptConflictError, RunStore
from agent_app.storage.intake import ingest_csv, load_authorized_dataset_bytes
from agent_app.verify.verifier import VerificationError


CELL = "RAW_CELL_SENTINEL_9911"
TRACEBACK = "RAW_TRACEBACK_SENTINEL_7733"
QUESTION = "Which asset is best?"
IMAGE = "sha256:" + "a" * 64
SESSION = "session_a"
THREAD = "thread_a"


class FixturePlanner:
    model_metadata = staticmethod(offline_model_metadata)

    def __init__(self):
        self.calls = []

    def propose_plan(self, plan_in, *, retry_feedback, retry_index, turn_context):
        self.calls.append((plan_in, retry_index, turn_context))
        if plan_in.question == QUESTION and not turn_context.confirmed_clarifications:
            return TerminalDecision(
                route="decision", decision=BoundaryPair(status="clarification", reason_code="ambiguous_metric"),
                detail_ids=["comparison_metric"],
            )
        return _l1_plan("L1-02", plan_in.ctx.datasets[0].id)


class FixtureExecutor:
    def __init__(self, store, root):
        self.store = store
        self.root = root
        self.staging_root = root / "staging"
        self.calls = []
        self.entered = Event()
        self.cancel_seen = Event()
        self.allow_cleanup = Event()
        self.block = False
        self.fail = False
        self.cleanup_confirmed = True
        self.startups = 0

    def startup_cleanup(self, *, image_id):
        assert image_id == IMAGE
        self.startups += 1

    def run_container(self, ticket, *, run_id, inputs, session_id, cancel, dataset_id=None, dataset_version=None, **kwargs):
        self.calls.append(run_id)
        workspace = self.root / run_id
        input_dir, output_dir = workspace / "in", workspace / "out"
        input_dir.mkdir(parents=True)
        output_dir.mkdir()
        self.store.create_run(
            run_id, session_id=session_id, dataset_id=dataset_id, dataset_version=dataset_version, staging_dir=workspace,
        )
        self.entered.set()
        if self.block:
            if not cancel.wait(10):
                raise AssertionError("The executor never received cancellation")
            self.cancel_seen.set()
            if not self.allow_cleanup.wait(10):
                raise AssertionError("The test never released cleanup")
        result = RunResult(
            run_id, IMAGE, container_id="fixture_container", exit_code=0,
            cleanup_confirmed=self.cleanup_confirmed, container_triggered=True,
        )
        if cancel.is_set() or self.fail:
            result.exit_code = 1 if cancel.is_set() else 3
            result.error_code = "CANCELLED" if cancel.is_set() else "EXEC_ERROR"
            result.stderr = TRACEBACK.encode()
            result.error_hint = TRACEBACK
            self.store.finish_run(run_id, "CANCELLED" if cancel.is_set() else "FAILED", result.error_code)
            return result
        for name, data in inputs.items():
            (input_dir / name).write_bytes(data)
        execute_dsl_job(ticket, input_dir, output_dir)
        result.outputs = collect_outputs(output_dir, workspace)
        return result


def _write_dataset(path, *, amount=20):
    path.write_text(
        "order_id,ingest_seq,order_date,category,region,amount_cny,is_refunded\n"
        f"{CELL},1,2025-10-05,east,east,{amount},0\n"
        f"o2,2,2025-11-20,{CELL},west,100,0\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def setup(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs.sqlite")
    store.init_db()
    executor = FixtureExecutor(store, tmp_path)
    planner = FixturePlanner()
    profiled = []

    def profile(_executor, store, image_id, *, session_id, dataset_id, dataset_version, inputs_root, **kwargs):
        record, _ = load_authorized_dataset_bytes(
            store, session_id=session_id, dataset_id=dataset_id, version=dataset_version, inputs_root=inputs_root,
        )
        profiled.append((session_id, dataset_id, dataset_version))
        result = ProfileOut.model_validate(profile_csv_path(
            record.stored_path, dataset_id=dataset_id, profile_id="prof_test",
        ))
        return ProfileRunResult(result, True, None, False, 0.0)

    monkeypatch.setattr(m1_graph, "run_profile_dataset", profile)
    runtime = InteractiveRuntime(
        executor=executor, store=store, image_id=IMAGE, planner=planner,
        inputs_root=tmp_path / "inputs", published_root=tmp_path / "published", logs_root=tmp_path / "logs",
        checkpoint_db_path=tmp_path / "checkpoints.sqlite",
    )
    record = ingest_csv(
        _write_dataset(tmp_path / "retail.csv"), store, runtime.inputs_root, session_id=SESSION, dataset_id="retail",
    )
    runtime.startup()
    try:
        yield runtime, record, planner, executor, profiled
    finally:
        executor.allow_cleanup.set()
        runtime.close()


def _submit(runtime, record=None, *, question="Summarize by category", session=SESSION, thread=THREAD):
    return runtime.submit_run(
        session, thread, question=question, dataset_records=[record] if record else None,
    )


def _pause(runtime, record, *, session=SESSION, thread=THREAD):
    handle = _submit(runtime, record, question=QUESTION, session=session, thread=thread)
    outcome = handle.result(10)
    assert outcome.answer.outcome.reason_code == "ambiguous_metric"
    pending = runtime.store.get_pending_interrupt(thread, session_id=session)
    assert pending["status"] == "PENDING"
    return handle, pending


def _resume(runtime, pending):
    return runtime.resume_clarification(
        pending["thread_id"], session_id=pending["session_id"], interrupt_id=pending["interrupt_id"],
        response=ClarificationResponse(clarifications={"comparison_metric": "total_amount_cny"}),
    )


def test_session_basis_reuse_and_dataset_isolation(setup, tmp_path):
    runtime, record, planner, _, profiled = setup
    first = _submit(runtime, record).result(10)
    assert first.failure is None
    assert planner.calls[0][2].last_basis_card is None
    assert not planner.calls[0][2].published_artifacts
    second = _submit(runtime).result(10)
    assert second.failure is None
    context = planner.calls[1][2]
    assert context.last_basis_card == first.bundle.published.basis_card
    assert context.last_basis_run_id == first.run_id
    assert context.published_artifacts[0].run_id == first.run_id
    assert context.published_artifacts[0].row_count == 2
    assert CELL not in context.model_dump_json()
    assert profiled[:2] == [(SESSION, "retail", 1)] * 2

    foreign = _submit(runtime, record, session="session_b", thread="thread_b")
    with pytest.raises(PermissionError):
        foreign.result(10)
    other_record = ingest_csv(
        tmp_path / "retail.csv", runtime.store, runtime.inputs_root, session_id="session_b", dataset_id="retail",
    )
    _submit(runtime, other_record, session="session_b", thread="thread_b").result(10)
    assert planner.calls[2][2].last_basis_card is None
    assert not planner.calls[2][2].published_artifacts
    with pytest.raises(PermissionError):
        _submit(runtime, record, session="session_b", thread=THREAD)

    updated = ingest_csv(
        _write_dataset(tmp_path / "retail.csv", amount=35), runtime.store, runtime.inputs_root,
        session_id=SESSION, dataset_id="retail",
    )
    _submit(runtime).result(10)
    assert updated.version == planner.calls[3][2].active_datasets[0].version == 2
    assert planner.calls[3][2].last_basis_card is None
    assert profiled[-1] == (SESSION, "retail", 2)


def test_row_followup_is_verified_and_has_no_model_or_container(setup):
    runtime, record, planner, executor, _ = setup
    first = _submit(runtime, record).result(10)
    artifact_id, = first.bundle.published.table_ids
    request = RowFollowupRequest(run_id=first.run_id, artifact_id=artifact_id, row_key="east")
    handle = runtime.submit_row_followup(SESSION, THREAD, request)
    answer = handle.result(10)
    assert answer.values == {"category": "east", "row_count": 1, "total_amount_cny": "20"}
    assert answer.basis_card == first.bundle.published.basis_card
    table = runtime.store.get_artifact_for_session(first.run_id, "table.json", SESSION)
    assert [(ref.run_id, ref.artifact_id, ref.artifact_sha256, ref.entry_id, ref.column_id) for ref in answer.evidence] == [
        (first.run_id, artifact_id, table["sha256"], "east", column) for column in answer.values
    ]
    assert answer.replay_summary.steps
    assert answer.container_triggered is False and answer.model_call_count == 0
    assert len(planner.calls) == len(executor.calls) == 1
    events = list(runtime.subscribe_events(handle.run_id, session_id=SESSION))
    assert [(e["state"], e["event_type"]) for e in events] == [("FOLLOWUP", "enter"), ("FOLLOWUP", "terminal")]
    assert events[-1]["payload"]["container_triggered"] is False
    assert events[-1]["payload"]["model_call_count"] == 0

    with pytest.raises(PermissionError):
        runtime.submit_row_followup("foreign_session", "foreign_thread", request)
    missing = runtime.submit_row_followup(
        SESSION, THREAD, request.model_copy(update={"row_key": "invalid_key"}),
    )
    with pytest.raises(LookupError):
        missing.result(10)
    for artifact in (table, runtime.store.get_artifact_for_session(first.run_id, "manifest.json", SESSION)):
        path = Path(artifact["path"])
        original = path.read_bytes()
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        try:
            bad = runtime.submit_row_followup(SESSION, THREAD, request)
            with pytest.raises(VerificationError, match="SHA-256"):
                bad.result(10)
        finally:
            path.write_bytes(original)


def test_checkpoint_and_event_hygiene(setup):
    runtime, record, _, executor, _ = setup
    assert CELL in str(_submit(runtime, record).result(10).bundle.table_data["rows"])
    _, pending = _pause(runtime, record)
    runtime.cancel_clarification(THREAD, session_id=SESSION, interrupt_id=pending["interrupt_id"])
    executor.fail = True
    assert _submit(runtime).result(10).failure.code == "RESOURCE_LIMIT"
    for path, tables in (
        (runtime.checkpoint_db_path, ("checkpoints", "writes")),
        (runtime.store.path, ("run_events", "pending_interrupts")),
    ):
        with sqlite3.connect(path) as connection:
            for table in tables:
                rows = connection.execute(f"SELECT * FROM {table}").fetchall()
                assert rows, table
                for row in rows:
                    for value in row:
                        data = value if isinstance(value, bytes) else str(value).encode()
                        assert CELL.encode() not in data, table
                        assert TRACEBACK.encode() not in data, table


def test_dedicated_graph_worker_owns_application_calls(setup, monkeypatch):
    runtime, record, _, _, _ = setup
    seen = []
    graph_type = type(runtime._graph)
    for name in ("stream", "get_state", "update_state"):
        original = getattr(graph_type, name)
        def checked(self, *args, _name=name, _original=original, **kwargs):
            seen.append((_name, get_ident()))
            if _name == "stream":
                assert kwargs["version"] == "v2"
                assert kwargs["stream_mode"] == ["updates", "custom"]
            return _original(self, *args, **kwargs)
        monkeypatch.setattr(graph_type, name, checked)

    saver = runtime_module.SqliteSaver
    original_get_tuple = saver.get_tuple

    def checked_get_tuple(self, *args, **kwargs):
        seen.append(("get_tuple", get_ident()))
        return original_get_tuple(self, *args, **kwargs)

    # LangGraph can write from an internal executor. Application-side reads use this worker.
    monkeypatch.setattr(saver, "get_tuple", checked_get_tuple)

    caller = get_ident()
    _submit(runtime, record).result(10)
    _, pending = _pause(runtime, record)
    assert _resume(runtime, pending).result(10).failure is None
    assert {name for name, _ in seen} == {"stream", "get_state", "update_state", "get_tuple"}
    assert {thread for _, thread in seen} == {runtime.worker_thread_id}
    assert runtime.worker_thread_id != caller


def test_interrupt_resume_exactly_once(setup):
    runtime, record, planner, executor, _ = setup
    handle, pending = _pause(runtime, record)
    prompt = ClarificationPrompt.model_validate_json(pending["prompt_json"])
    assert prompt.interrupt_id == pending["interrupt_id"]
    events = list(runtime.subscribe_events(handle.run_id, session_id=SESSION))
    assert [event["event_type"] for event in events[-2:]] == ["clarification", "terminal"]
    assert events[-1]["status"] == "PAUSED"
    assert not executor.calls
    with pytest.raises(PendingClarificationError):
        _submit(runtime, record)
    with pytest.raises(ValueError, match="requested fields"):
        runtime.resume_clarification(
            THREAD, session_id=SESSION, interrupt_id=prompt.interrupt_id,
            response=ClarificationResponse(clarifications={"unexpected": "basis"}),
        )

    barrier = Barrier(6)
    def attempt():
        barrier.wait(10)
        try:
            return _resume(runtime, pending)
        except InterruptConflictError:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: attempt(), range(6)))
    resumed, = [result for result in results if result is not None]
    outcome = resumed.result(10)
    assert outcome.run_id != handle.run_id and outcome.failure is None
    assert outcome.plan_retry_count == outcome.heal_count == 0
    plan_in, retry_index, context = planner.calls[-1]
    assert plan_in.ctx.run_id == resumed.run_id
    assert retry_index == plan_in.ctx.plan_retry_count == plan_in.ctx.heal_count == 0
    assert context.confirmed_clarifications == {"comparison_metric": "total_amount_cny"}
    state = runtime.store.get_pending_interrupt(THREAD, session_id=SESSION)
    assert state["status"] == "RESOLVED" and state["resume_run_id"] == resumed.run_id
    assert runtime.store.get_run(resumed.run_id)["parent_run_id"] == handle.run_id
    _submit(runtime).result(10)
    assert planner.calls[-1][2].confirmed_clarifications == context.confirmed_clarifications


def test_crash_reconciliation_and_cancel_clarification(setup):
    runtime, record, _, executor, _ = setup
    _, pending = _pause(runtime, record)
    runtime.store.claim_interrupt_resume(
        THREAD, session_id=SESSION, interrupt_id=pending["interrupt_id"], resume_run_id="run_orphan",
    )
    runtime.startup()
    assert executor.startups == 2
    recovered = runtime.store.get_pending_interrupt(THREAD, session_id=SESSION)
    assert recovered["status"] == "PENDING" and recovered["resume_run_id"] is None
    assert runtime.store.get_run("run_orphan")["status"] == "INTERRUPTED"
    assert _resume(runtime, recovered).result(10).failure is None

    other = ingest_csv(
        _write_dataset(runtime.inputs_root.parent / "other.csv", amount=50), runtime.store, runtime.inputs_root,
        session_id=SESSION, dataset_id="retail",
    )
    _, pending = _pause(runtime, other)
    with pytest.raises(PermissionError):
        runtime.cancel_clarification(THREAD, session_id="another_session")
    runtime.cancel_clarification(THREAD, session_id=SESSION, interrupt_id=pending["interrupt_id"])
    assert runtime.store.get_pending_interrupt(THREAD, session_id=SESSION)["status"] == "CANCELLED"
    assert _submit(runtime).result(10).failure is None


def test_event_replay_cancellation_and_shared_slot(setup):
    runtime, record, _, executor, _ = setup
    _, pending = _pause(runtime, record)
    other = ingest_csv(
        runtime.inputs_root.parent / "retail.csv", runtime.store, runtime.inputs_root,
        session_id="session_b", dataset_id="retail",
    )
    executor.block = True
    work = _submit(runtime, other, session="session_b", thread="thread_b")
    assert executor.entered.wait(10)
    store = runtime.store
    early = store.list_run_events(work.run_id, session_id="session_b")
    assert early and early[0]["event_seq"] == 1
    with pytest.raises(PermissionError):
        list(runtime.subscribe_events(work.run_id, session_id=SESSION))
    with pytest.raises(PermissionError):
        runtime.cancel_run(work.run_id, session_id=SESSION)
    with pytest.raises(ExecutionSlotBusyError):
        _submit(runtime, other, session="session_b", thread="thread_b")
    with pytest.raises(ExecutionSlotBusyError):
        _resume(runtime, pending)
    with pytest.raises(ExecutionSlotBusyError):
        runtime.execution_slot.try_acquire("tool_a", "mcp")

    with ThreadPoolExecutor(max_workers=1) as pool:
        stream = runtime.subscribe_events(work.run_id, session_id="session_b")
        root_event = next(stream)
        live = pool.submit(list, stream)
        try:
            assert runtime.cancel_run(work.run_id, session_id="session_b")
            assert executor.cancel_seen.wait(10)
            with pytest.raises(ExecutionSlotBusyError):
                runtime.execution_slot.try_acquire("tool_a", "mcp")
        finally:
            executor.allow_cleanup.set()
        events = [root_event, *live.result(10)]
    assert work.result(10).failure.code == "CANCELLED"
    assert store.get_run(work.run_id)["status"] == events[-1]["status"] == "CANCELLED"
    assert [event["event_seq"] for event in events] == list(range(1, len(events) + 1))
    assert events[-1]["event_type"] == "terminal"
    assert list(runtime.subscribe_events(work.run_id, session_id="session_b", after_seq=1)) == events[1:]

    lease = runtime.execution_slot.try_acquire("tool_a", "mcp")
    lease.release()
    executor.block = False
    assert _resume(runtime, pending).result(10).failure is None
