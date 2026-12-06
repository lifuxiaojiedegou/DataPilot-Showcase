import json
import sqlite3
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, get_ident

import pytest

from agent_app.budget import offline_model_metadata
from agent_app.graph import m1_graph
from agent_app.interactive import runtime as runtime_module
from agent_app.interactive.runtime import ExecutionSlotBusyError, InteractiveRuntime, PendingClarificationError
from agent_app.interactive.schemas import ClarificationPrompt, ClarificationResponse, RowFollowupRequest
from agent_app.planner.fixtures import _aggregate, _field, _l1_plan, _make_plan, _order_dates, _refund
from agent_app.runtime_core import dsl_engine
from agent_app.runtime_core.dsl_engine import execute_dsl_job
from agent_app.runtime_core.profile import profile_cache_version, profile_csv_path
from agent_app.sandbox.collector import collect_outputs
from agent_app.sandbox.executor import RunResult
from agent_app.sandbox.profile_runner import ProfileRunResult
from agent_app.schemas import BoundaryPair, ProfileOut, TerminalDecision
from agent_app.schemas.plan import ChartSpec, SortKey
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


def test_time_clarification_expires_on_fresh_turn(setup, monkeypatch):
    runtime, record, planner, _, _ = setup
    assert _submit(runtime, record).result(10).failure is None
    persisted = {"comparison_metric": "total_amount_cny", "published_at_column": "c03"}
    summary = runtime.get_session_summary(SESSION, THREAD).model_copy(update={"confirmed_clarifications": persisted})
    runtime._dispatch(lambda: runtime._graph.update_state(
        runtime._config(THREAD), {"summary": summary.model_dump(mode="json")}, as_node="SAVE_SUMMARY",
    )).result(10)
    original_propose_plan = planner.propose_plan

    def ask_time(plan_in, *, retry_feedback, retry_index, turn_context):
        if plan_in.question == "帮我看看最近销售额怎么样" and "time_range" not in turn_context.confirmed_clarifications:
            planner.calls.append((plan_in, retry_index, turn_context))
            return TerminalDecision(
                route="decision", decision=BoundaryPair(status="clarification", reason_code="ambiguous_metric"),
                detail_ids=["time_range"],
            )
        return original_propose_plan(
            plan_in, retry_feedback=retry_feedback, retry_index=retry_index, turn_context=turn_context,
        )

    monkeypatch.setattr(planner, "propose_plan", ask_time)
    question = "帮我看看最近销售额怎么样"
    assert _submit(runtime, question=question).result(10).answer.details.clarification_fields == ["time_range"]
    pending = runtime.store.get_pending_interrupt(THREAD, session_id=SESSION)
    resumed = runtime.resume_clarification(
        THREAD, session_id=SESSION, interrupt_id=pending["interrupt_id"],
        response=ClarificationResponse(clarifications={"time_range": "最近20天"}),
    )
    assert resumed.result(10).failure is None
    assert planner.calls[-1][2].confirmed_clarifications == {**persisted, "time_range": "最近20天"}
    assert runtime.get_session_summary(SESSION, THREAD).confirmed_clarifications["time_range"] == "最近20天"

    assert _submit(runtime, question=question).result(10).answer.details.clarification_fields == ["time_range"]
    assert planner.calls[-1][2].confirmed_clarifications == persisted
    assert runtime.get_session_summary(SESSION, THREAD).confirmed_clarifications == persisted


def test_planner_receives_recent_turns_with_readable_replay_labels(setup, monkeypatch):
    runtime, record, planner, executor, _ = setup
    png = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg==")
    monkeypatch.setattr(dsl_engine, "render_bar_chart", lambda _, path: path.write_bytes(png))
    profile = ProfileOut.model_validate(profile_csv_path(
        record.stored_path, dataset_id=record.dataset_id, profile_id="prof_test",
    ))
    runtime.store.put_cached_profile(
        record.sha256, profile.model_dump_json(), sheet=record.sheet, parser_profile_id=record.parser_profile_id,
        profile_version=profile_cache_version(record.header_row, record.text_columns),
    )
    chart_question = "帮我把销售额按天画个图"
    original_propose_plan = planner.propose_plan

    def plan_chart(plan_in, *, retry_feedback, retry_index, turn_context):
        if plan_in.question == chart_question:
            return _make_plan(
                record.dataset_id, [*_order_dates("2025-10-01", "2025-12-31"), _refund(0)],
                [_field("order_date", "string", source="c03"), _field("daily_sales", "decimal", "CNY")],
                group_by=["c03"], aggregations=[_aggregate("daily_sales", "sum", "c06")],
                order_by=[SortKey(column_id="c03", direction="asc")], key_columns=["order_date"],
                chart=ChartSpec(kind="bar", step_id="s3", x="c03", y="daily_sales"),
            )
        return original_propose_plan(
            plan_in, retry_feedback=retry_feedback, retry_index=retry_index, turn_context=turn_context,
        )

    monkeypatch.setattr(planner, "propose_plan", plan_chart)
    assert _submit(runtime, record, question=chart_question).result(10).failure is None
    assert _submit(runtime, question="你好").guidance
    _, pending = _pause(runtime, record)
    runtime.cancel_clarification(THREAD, session_id=SESSION, interrupt_id=pending["interrupt_id"])
    executor.fail = True
    assert _submit(runtime, question="Failed analysis").result(10).failure.code == "RESOURCE_LIMIT"
    executor.fail = False
    for status in ("CANCELLED", "INTERRUPTED"):
        run_id = f"run_{status.lower()}"
        runtime.store.create_run(run_id, session_id=SESSION, thread_id=THREAD, question=status)
        runtime.store.finish_run(run_id, status)

    assert _submit(runtime, question="不是最近二十天的图，是整张表的").result(10).failure is None
    chart, guidance, clarification, failed = planner.calls[-1][2].recent_turns
    assert (chart.question, chart.status, chart.output_kind) == (chart_question, "completed", "chart")
    assert "chart(bar x=order_date, y=daily_sales)" in chart.summary
    assert "group_by=order_date" in chart.summary
    assert 'order_date ≥ "2025-10-01", order_date ≤ "2025-12-31", is_refunded = 0' in chart.summary
    assert "daily_sales=sum(amount_cny)" in chart.summary
    assert guidance.output_kind == "guidance"
    assert clarification.summary == "asked clarification: comparison_metric"
    assert failed.summary == "failed(RESOURCE_LIMIT)"
    assert "recent_turns" not in runtime.get_session_summary(SESSION, THREAD).model_dump()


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


def test_implicit_submit_does_not_block_sse_while_waiting_for_checkpoint(setup, monkeypatch):
    runtime, record, _, _, _ = setup
    first = _submit(runtime, record)
    assert first.result(10).failure is None
    terminal = list(runtime.subscribe_events(first.run_id, session_id=SESSION))[-1]
    loading, release = Event(), Event()
    load_summary = runtime._load_summary

    def wait_for_checkpoint(*args):
        loading.set()
        assert release.wait(10)
        return load_summary(*args)

    monkeypatch.setattr(runtime, "_load_summary", wait_for_checkpoint)
    with ThreadPoolExecutor(max_workers=2) as pool:
        submit = pool.submit(_submit, runtime)
        try:
            assert loading.wait(10)
            with pytest.raises(ExecutionSlotBusyError):
                _submit(runtime, record)
            replay = pool.submit(lambda: list(runtime.subscribe_events(
                first.run_id, session_id=SESSION, after_seq=terminal["event_seq"],
            )))
            assert replay.result(3) == []
        finally:
            release.set()
        assert submit.result(10).result(10).failure is None


def test_delete_session_drains_checkpoint_command_when_close_races(setup, monkeypatch):
    runtime, record, _, _, _ = setup
    assert _submit(runtime, record).result(10).failure is None
    deleting, release, shutdown = Event(), Event(), Event()
    delete_thread = runtime._saver.delete_thread
    commands = runtime._commands

    def wait_for_close(thread_id):
        deleting.set()
        assert release.wait(10)
        delete_thread(thread_id)

    class ObservedQueue:
        def put(self, command):
            commands.put(command)
            if command is None:
                shutdown.set()

        def get(self):
            return commands.get()

    monkeypatch.setattr(runtime._saver, "delete_thread", wait_for_close)
    monkeypatch.setattr(runtime, "_commands", ObservedQueue())
    with ThreadPoolExecutor(max_workers=2) as pool:
        delete = pool.submit(runtime.delete_session, SESSION)
        try:
            assert deleting.wait(10)
            close = pool.submit(runtime.close)
            assert shutdown.wait(10)
            with pytest.raises(RuntimeError, match="Interactive runtime is closed"):
                runtime._dispatch(lambda: None)
        finally:
            release.set()
        assert delete.result(10) == [(record.stored_path, record.sha256)]
        close.result(10)
    assert runtime.store.get_session(SESSION) is None
    assert runtime.slot_status() == (False, None)


@pytest.mark.parametrize("via_runtime", [True, False])
def test_dataset_deletion_filters_checkpoint_and_planner_context(setup, via_runtime):
    runtime, record, planner, _, _ = setup
    deleted = ingest_csv(
        runtime.inputs_root.parent / "retail.csv", runtime.store, runtime.inputs_root,
        session_id=SESSION, dataset_id="deleted",
    )
    first = _submit(runtime, record).result(10)
    _, pending = _pause(runtime, deleted)
    last = _resume(runtime, pending).result(10)
    assert last.failure is None
    summary = runtime.get_session_summary(SESSION, THREAD)
    assert summary.active_datasets == [runtime._pointer(deleted)]
    assert summary.confirmed_clarifications
    assert summary.last_basis_run_id == last.run_id
    # Seed a checkpoint for a turn that selected both datasets.
    summary.active_datasets.append(runtime._pointer(record))
    runtime._dispatch(lambda: runtime._graph.update_state(
        runtime._config(THREAD), {"summary": summary.model_dump(mode="json")}, as_node="SAVE_SUMMARY",
    )).result(10)

    delete = runtime.delete_dataset_for_session if via_runtime else runtime.store.delete_dataset_for_session
    delete(SESSION, deleted.dataset_id)
    summary = runtime.get_session_summary(SESSION, THREAD)
    assert summary.active_datasets == [runtime._pointer(record)]
    assert not summary.confirmed_clarifications
    assert summary.last_basis_card is None and summary.last_basis_run_id is None
    assert [pointer.run_id for pointer in summary.published_artifacts] == [first.run_id]
    if via_runtime:
        saved = runtime._dispatch(lambda: runtime._snapshot(THREAD).values["summary"]).result(10)
        assert saved == summary.model_dump(mode="json")

    assert _submit(runtime).result(10).failure is None
    context = planner.calls[-1][2]
    assert context.active_datasets == [runtime._pointer(record)]
    assert [pointer.run_id for pointer in context.published_artifacts] == [first.run_id]
    assert context.last_basis_card is None and not context.confirmed_clarifications


def test_failed_submit_preparation_does_not_create_running_row(setup, monkeypatch):
    runtime, record, _, _, _ = setup
    with pytest.raises(RuntimeError, match="Offline dictionary RAG is not loaded"):
        runtime.submit_run(SESSION, THREAD, question=QUESTION, dataset_records=[record], rag_enabled=True)
    assert runtime.store.list_runs_for_session(SESSION) == []
    assert runtime.slot_status() == (False, None)

    def fail_launch(*args):
        raise RuntimeError("Injected launch failure")

    monkeypatch.setattr(runtime, "_launch", fail_launch)
    with pytest.raises(RuntimeError, match="Injected launch failure"):
        _submit(runtime, record)
    run, = runtime.store.list_runs_for_session(SESSION)
    assert run["status"] == "FAILED"
    assert runtime.slot_status() == (False, None)


def test_post_commit_checkpoint_failure_keeps_success_event(setup, monkeypatch):
    runtime, record, _, _, _ = setup

    def fail_checkpoint(*args, **kwargs):
        raise sqlite3.OperationalError("Injected checkpoint failure")

    monkeypatch.setattr(runtime._graph, "update_state", fail_checkpoint)
    handle = _submit(runtime, record)
    with pytest.raises(sqlite3.OperationalError, match="Injected checkpoint failure"):
        handle.result(10)
    run = runtime.store.get_run(handle.run_id)
    terminal = list(runtime.subscribe_events(handle.run_id, session_id=SESSION))[-1]
    assert terminal["event_type"] == "terminal"
    assert terminal["status"] == run["status"] == "SUCCEEDED"
    assert run["answer_json"] and runtime.store.list_artifacts(handle.run_id)
    assert terminal["payload"]["result_id"] == json.loads(run["answer_json"])["published"]["result_id"]


def test_cancel_before_publication_seal_discards_staged_artifacts(setup, monkeypatch):
    runtime, record, _, _, _ = setup
    sealing, continue_seal = Event(), Event()
    seal = runtime._seal

    def pause_at_seal(job):
        sealing.set()
        assert continue_seal.wait(10)
        return seal(job)

    monkeypatch.setattr(runtime, "_seal", pause_at_seal)
    handle = _submit(runtime, record)
    publication = runtime.published_root / handle.run_id
    try:
        assert sealing.wait(10)
        assert publication.is_dir()
        assert runtime.store.get_run(handle.run_id)["status"] == "RUNNING"
        assert runtime.store.list_artifacts(handle.run_id) == []
        assert runtime.cancel_run(handle.run_id, session_id=SESSION)
    finally:
        continue_seal.set()
    assert handle.result(10).failure.code == "CANCELLED"
    assert runtime.store.get_run(handle.run_id)["status"] == "CANCELLED"
    assert runtime.store.list_artifacts(handle.run_id) == []
    assert not publication.exists()


@pytest.mark.parametrize("route", ["dsl", "decision"])
def test_success_commit_seals_cancellation_and_includes_metadata(setup, monkeypatch, route):
    runtime, record, planner, _, _ = setup
    committed, continue_graph = Event(), Event()
    question = "Summarize by category"
    commit_name = "publish_run_artifacts"
    if route == "decision":
        question = "Forecast next month's revenue"
        commit_name = "record_completed_decision_run"
        monkeypatch.setattr(planner, "propose_plan", lambda *args, **kwargs: TerminalDecision(
            route="decision", decision=BoundaryPair(status="refused", reason_code="unsupported_forecast"), detail_ids=[],
        ))
    commit = getattr(runtime.store, commit_name)

    def pause_after_commit(*args, **kwargs):
        commit(*args, **kwargs)
        committed.set()
        assert continue_graph.wait(10)

    def reject_separate_metadata_write(*args, **kwargs):
        raise sqlite3.OperationalError("Success metadata must be written inside the commit")

    monkeypatch.setattr(runtime.store, commit_name, pause_after_commit)
    monkeypatch.setattr(runtime.store, "update_run_metadata", reject_separate_metadata_write)
    handle = runtime.submit_run(
        SESSION, THREAD, question=question, dataset_records=[record],
        rag_excerpts=[{"document_id": "sample_doc", "text": "Example context"}],
    )
    try:
        assert committed.wait(10)
        run = runtime.store.get_run(handle.run_id)
        assert run["status"] == "SUCCEEDED"
        assert run["route"] == route
        assert json.loads(run["rag_sources_json"]) == ["sample_doc"]
        assert bool(runtime.store.list_artifacts(handle.run_id)) == (route == "dsl")
        assert not runtime.cancel_run(handle.run_id, session_id=SESSION)
    finally:
        continue_graph.set()
    outcome = handle.result(10)
    assert run["verification_level"] == (outcome.bundle.published.verification_level if outcome.bundle else None)
    assert run["outcome_kind"] == ("completed" if route == "dsl" else "refused")
    assert run["answer_json"] == outcome.answer.model_dump_json()
    assert Path(run["trace_path"]) == outcome.trace_path
    events = list(runtime.subscribe_events(handle.run_id, session_id=SESSION))
    assert events[-1]["status"] == "SUCCEEDED"


def test_publication_rolls_back_if_success_metadata_cannot_be_written(setup):
    runtime, record, _, _, _ = setup
    with sqlite3.connect(runtime.store.path) as connection:
        connection.execute(
            """
            CREATE TRIGGER reject_answer_metadata
            BEFORE UPDATE OF answer_json ON runs
            WHEN NEW.answer_json IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'Injected metadata failure'); END
            """
        )

    handle = _submit(runtime, record)
    failure = handle.result(10).failure
    assert failure.code == "INFRA_ERROR"
    assert failure.hint == "Could not commit the verified publication"
    run = runtime.store.get_run(handle.run_id)
    events = list(runtime.subscribe_events(handle.run_id, session_id=SESSION))
    assert run["status"] == events[-1]["status"] == "FAILED"
    assert run["answer_json"] is None
    assert run["published_dir"] is None
    assert runtime.store.list_artifacts(handle.run_id) == []
    assert not (runtime.published_root / handle.run_id).exists()
