"""Single-worker orchestration for checkpointed interactive analysis."""

import inspect
import json
import re
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from itertools import islice
from pathlib import Path
from queue import SimpleQueue
from threading import Condition, Event, Lock, Thread, get_ident
from time import monotonic
from typing import Any, TypedDict, get_args
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END
from langgraph.types import Command, interrupt
from pydantic import TypeAdapter, ValidationError

from agent_app.budget import UsageSource, offline_model_metadata
from agent_app.dsl.validator import NO_FILING_AT_CUTOFF_PUBLISHED_AT, _reachable_steps
from agent_app.graph.m1_graph import GraphRunOutcome, _State, _build_core_graph, _failure, _needs_clarification, run_m1_graph
from agent_app.graph.trace import StateName, TraceWriter
from agent_app.planner.base import PlannerProvider
from agent_app.rag.dictionary import RagQueryError
from agent_app.semantic import (
    MetricDefinition,
    MetricDefinitionInput,
    WorkspacePreferences,
    WorkspacePreferencesInput,
    build_semantic_excerpts,
    get_preset_pack,
    list_preset_packs,
    merge_rag_excerpts,
    preferences_to_prompt_dict,
)
from agent_app.runtime_core.profile import is_period_end_label, resolve_disclosure_column
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.schemas import PlanOut, ProfileOut, PythonIntent
from agent_app.schemas.common import Dataset, Text
from agent_app.schemas.result import BoundaryAnswer
from agent_app.storage.db import InterruptConflictError, RunStore, SessionInUseError
from agent_app.storage.intake import DatasetRecord, IntakeError, prepare_dataset_options, register_dataset_options
from agent_app.verify.verifier import VerificationError

from .evidence import (
    RowEvidenceResult, _json_object, _read_verified, build_dynamic_turn_context, build_published_artifact_pointer,
    inspect_published_row_evidence, summarize_turn_plan,
)
from .guidance import cached_dataset_profile, guidance_reply, is_guidance_question
from .investigator import InvestigationOutcome, is_investigation_question, run_investigation
from .refinement import load_prior_plan
from .schemas import (
    BoundedText, ClarificationOption, ClarificationPrompt, ClarificationResponse, DatasetPointer,
    InvestigationReport, RowFollowupRequest, SessionSummary, TurnMemory,
)


class ExecutionSlotBusyError(RuntimeError):
    pass


class PendingClarificationError(InterruptConflictError):
    pass


class RuntimeNotReadyError(RuntimeError):
    pass


class SlotLease:
    def __init__(self, slot: "ExecutionSlot", owner_id: str, kind: str):
        self._slot = slot
        self.owner_id = owner_id
        self.kind = kind

    def release(self) -> None:
        self._slot._release(self)


class ExecutionSlot:
    """Shared admission for operations that own the execution environment."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._lease: SlotLease | None = None

    def try_acquire(self, owner_id: str, kind: str) -> SlotLease:
        with self._lock:
            if self._lease is not None:
                raise ExecutionSlotBusyError("Execution slot is busy")
            self._lease = SlotLease(self, owner_id, kind)
            return self._lease

    def _release(self, lease: SlotLease) -> None:
        with self._lock:
            if self._lease is lease:
                self._lease = None

    def status(self) -> tuple[bool, str | None]:
        with self._lock:
            lease = self._lease
            if lease is None:
                return False, None
            return True, lease.owner_id if lease.kind in {"run", "resume", "row_followup"} else None


RunResult = GraphRunOutcome | RowEvidenceResult | InvestigationOutcome | str
_QUESTION = TypeAdapter(Text)
_SESSION_IDENTIFIER = TypeAdapter(BoundedText)
_PENDING = {"PENDING", "RESUMING"}
_DISCLOSURE_FIELD = "published_at_column"
_SKIP_DISCLOSURE = "no_disclosure_constraint"
_DISCLOSURE_PROMPT = "检测到历史时点或跨期财报分析，请选择哪一列表示当时已公开的披露日期："
_DISCLOSURE_LABEL = re.compile(r"公告|披露|公布|发布|disclos|filing|publish|announc", re.IGNORECASE)
_DATE_KINDS = {"date", "timestamp"}
_TURN_SCOPED_CLARIFICATION_KEYS = frozenset({"time_range", "date_range", "period", "start_date", "end_date"})


def _profile_date_range(profiles: Mapping[str, ProfileOut] | None) -> str | None:
    if not profiles:
        return None
    mins = [
        column.min_date for profile in profiles.values() for column in profile.columns
        if column.kind in _DATE_KINDS and column.min_date
    ]
    maxs = [
        column.max_date for profile in profiles.values() for column in profile.columns
        if column.kind in _DATE_KINDS and column.max_date
    ]
    if not mins or not maxs:
        return None
    return f"{min(mins)} 至 {max(maxs)}"


def _clarification_prompt_text(fields: Sequence[str], *, date_range: str | None = None) -> str:
    requested = set(fields)
    time_example = "最近 30 天（按表内最新日期回溯）或具体起止日期"
    span_note = f"（当前表日期范围：{date_range}）" if date_range else ""
    if requested & {"metric", "compare_metric"}:
        if requested & _TURN_SCOPED_CLARIFICATION_KEYS:
            return f"你想看哪个指标和哪段时间？{span_note}时间范围可以填写{time_example}。"
        return "你想用哪个指标衡量表现？请选择或填写一个指标。"
    if requested & _TURN_SCOPED_CLARIFICATION_KEYS:
        return f"想看哪段时间的数据？{span_note}可以填写{time_example}。"
    return "继续分析前，请补充下方所需的口径。"


def _has_financial_disclosure_signal(profile: ProfileOut) -> bool:
    return any(
        is_period_end_label(column.label)
        or (column.kind in _DATE_KINDS and _DISCLOSURE_LABEL.search(column.label))
        for column in profile.columns
    )


def _rag_event_fields(run: sqlite3.Row) -> dict:
    sources = json.loads(run["rag_sources_json"]) if run["rag_sources_json"] else []
    return {"rag_sources": sources} if sources else {}


@dataclass(frozen=True)
class RunHandle:
    run_id: str
    _future: Future[RunResult] = field(repr=False)
    guidance: str | None = None

    def result(self, timeout: float | None = None) -> RunResult:
        return self._future.result(timeout)


@dataclass
class _Job:
    run_id: str
    session_id: str
    thread_id: str
    lease: SlotLease
    cancel: Event = field(default_factory=Event)
    sealed: bool = False
    cleanup_confirmed: bool = True
    pending_narration: dict[str, Any] | None = None


class _CheckpointState(TypedDict, total=False):
    run_id: str
    summary: dict
    clarification_fields: list[str]
    clarification_options: list[dict]
    clarification_date_range: str | None
    disclosure_dataset_id: str | None
    disclosure_confirmations: dict[str, int]


@dataclass(frozen=True)
class _RunOptions:
    authorized_python_approvals: frozenset[str] = frozenset()
    authorized_period_end_overrides: frozenset[str] = frozenset()
    rag_excerpts: tuple[dict[str, str], ...] = ()
    rag_enabled: bool = False
    replay_plan: PlanOut | PythonIntent | None = None


@dataclass(frozen=True)
class _BoundPlanner:
    model_metadata: Callable
    propose_plan: Callable
    consume_last_usage: Callable[[], tuple[int | None, int | None, UsageSource]] | None = None
    serialized_request_for_budget: Callable | None = None


@dataclass
class _Invocation:
    job: _Job
    handlers: dict
    state: _State
    summary: SessionSummary
    allow_disclosure_clarification: bool
    disclosure_confirmations: dict[str, int]
    exception: Exception | None = None


class _RunExecutor:
    """Carry cancellation and cleanup confirmation through every core container call."""

    def __init__(self, executor: SandboxExecutor, job: _Job):
        self._executor = executor
        self._job = job

    def __getattr__(self, name):
        return getattr(self._executor, name)

    def run_container(self, ticket, **kwargs):
        previous = self._job.cleanup_confirmed
        self._job.cleanup_confirmed = False
        result = self._executor.run_container(ticket, **{**kwargs, "cancel": self._job.cancel})
        triggered = result.container_triggered or result.container_id is not None
        self._job.cleanup_confirmed = previous and (not triggered or result.cleanup_confirmed)
        return result


class InteractiveRuntime:
    def __init__(
        self, *, executor: SandboxExecutor, store: RunStore, image_id: str, planner: PlannerProvider,
        checkpoint_db_path: Path, published_root: Path, logs_root: Path, inputs_root: Path | None = None,
        execution_slot: ExecutionSlot | None = None, rag_retriever=None, narrator=None, **graph_options,
    ) -> None:
        self.executor = executor
        self.store = store
        self.image_id = image_id
        self.planner = planner
        self.checkpoint_db_path = Path(checkpoint_db_path)
        self.published_root = published_root
        self.logs_root = logs_root
        self.inputs_root = inputs_root
        self.execution_slot = execution_slot if execution_slot is not None else ExecutionSlot()
        self.rag_retriever = rag_retriever
        self.narrator = narrator
        self._investigation_proposer = graph_options.pop("investigation_proposer", None)
        self._graph_options = graph_options
        self._commands: SimpleQueue = SimpleQueue()
        self._worker_thread: Thread | None = None
        self.worker_thread_id: int | None = None
        self._saver: SqliteSaver | None = None
        self._ready = False
        self._closed = False
        self._lifecycle = Lock()
        self._control = Lock()
        self._options_locks: dict[tuple[str, str], tuple[Lock, int]] = {}
        self._command_lock = Lock()
        self._events = Condition()
        self._active: _Job | None = None
        self._unclean_lease: SlotLease | None = None
        self._invocations: dict[str, _Invocation] = {}
        self._summary_cache: dict[str, SessionSummary] = {}
        self._narration_lock = Lock()
        self._narration_cancel = Event()
        self._narration_tasks: dict[str, Thread] = {}
        parameters = inspect.signature(planner.propose_plan).parameters
        self._context_arg = next(
            (name for name in ("turn_context", "session_summary") if name in parameters
             and parameters[name].kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)),
            None,
        )
        self._planner_takes_approvals = (
            "authorized_python_approvals" in parameters and parameters["authorized_python_approvals"].kind
            in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )

    @property
    def ready(self) -> bool:
        return self._ready

    def slot_status(self) -> tuple[bool, str | None]:
        return self.execution_slot.status()

    @contextmanager
    def dataset_options_lock(self, session_id: str, dataset_id: str) -> Iterator[None]:
        key = (session_id, dataset_id)
        with self._control:
            lock, users = self._options_locks[key] if key in self._options_locks else (Lock(), 0)
            self._options_locks[key] = (lock, users + 1)
        try:
            with lock:
                yield
        finally:
            with self._control:
                _, users = self._options_locks[key]
                if users == 1:
                    del self._options_locks[key]
                else:
                    self._options_locks[key] = (lock, users - 1)

    def finish_profile(self, lease: SlotLease, *, cleanup_confirmed: bool) -> None:
        with self._control:
            if cleanup_confirmed:
                lease.release()
            else:
                self._ready = False
                self._unclean_lease = lease

    def delete_dataset_for_session(self, session_id: str, dataset_id: str) -> list[tuple[Path, str]]:
        with self._control:
            if self._active is not None:
                self.store.require_dataset_deletable(session_id, dataset_id, active_run_id=self._active.run_id)
            if self._worker_thread is None:
                return self.store.delete_dataset_for_session(session_id, dataset_id)
            # Serialize deletion with planning so an in-flight turn keeps its publication context.
            future = self._dispatch(partial(self._delete_dataset_and_prune, session_id, dataset_id))
        return future.result()

    def _delete_dataset_and_prune(self, session_id: str, dataset_id: str) -> list[tuple[Path, str]]:
        with self._control:
            snapshots = self.store.delete_dataset_for_session(session_id, dataset_id)
            session = self.store.get_session(session_id)
        if session is not None:
            self._prune_checkpoint_summary(session_id, session["thread_id"])
        return snapshots

    def delete_session(self, session_id: str) -> list[tuple[Path, str]]:
        lease = self.execution_slot.try_acquire(f"delete_session_{uuid4().hex}", "delete_session")
        try:
            with self._control:
                self._require_ready()
                if self._active is not None and self._active.session_id == session_id:
                    raise SessionInUseError("A running analysis belongs to this session")
                active_run_id = self._active.run_id if self._active is not None else None
                thread_id, snapshots = self.store.delete_session(session_id, active_run_id=active_run_id)
                self._summary_cache.pop(thread_id, None)
                future = self._dispatch(lambda: self._saver.delete_thread(thread_id) if self._saver is not None else None)
            future.result()
            return snapshots
        finally:
            lease.release()

    def startup(self) -> None:
        with self._lifecycle:
            with self._control:
                if self._closed:
                    raise RuntimeError("Interactive runtime is closed")
                if self._active is not None:
                    raise ExecutionSlotBusyError("Execution slot is busy")
                lease = self._unclean_lease or self.execution_slot.try_acquire("startup", "startup")
                self._ready = False
            try:
                self.executor.startup_cleanup(image_id=self.image_id)
            except BaseException:
                with self._control:
                    self._unclean_lease = lease
                raise
            try:
                self.store.init_db()
                if self._worker_thread is None:
                    ready = Future()
                    self._worker_thread = Thread(target=self._work, args=(ready,), name="interactive-graph", daemon=True)
                    self._worker_thread.start()
                    try:
                        ready.result()
                    except BaseException:
                        self._worker_thread.join()
                        self._worker_thread = None
                        raise
                self._dispatch(self._reconcile_interrupts).result()
                with self._control:
                    self._ready = True
            finally:
                with self._control:
                    self._unclean_lease = None
                    lease.release()

    def wait_for_narration(self, run_id: str, timeout: float | None = 5.0) -> None:
        with self._narration_lock:
            thread = self._narration_tasks.get(run_id)
        if thread is not None:
            thread.join(timeout=timeout)

    def _start_narration(self, spec: dict[str, Any]) -> None:
        run_id = spec["run_id"]
        if self._narration_cancel.is_set() or self.narrator is None:
            return
        thread = Thread(
            target=self._run_narration,
            args=(spec,),
            name=f"narrate-{run_id[:12]}",
            daemon=True,
        )
        with self._narration_lock:
            if self._narration_cancel.is_set():
                return
            self._narration_tasks[run_id] = thread
        thread.start()

    def _run_narration(self, spec: dict[str, Any]) -> None:
        run_id = spec["run_id"]
        try:
            if self._narration_cancel.is_set() or self.narrator is None:
                return
            narrate_kwargs: dict[str, Any] = {
                "run_id": run_id,
                "route": spec["route"],
                "question": spec["question"],
                "answer": spec["answer"],
                "bundle": spec["bundle"],
                "store": self.store,
                "budget_config": self._graph_options.get("budget_config"),
                "cancel": self._narration_cancel,
            }
            if spec.get("column_labels") and "column_labels" in inspect.signature(self.narrator.narrate).parameters:
                narrate_kwargs["column_labels"] = spec["column_labels"]
            narration = self.narrator.narrate(**narrate_kwargs)
            if narration is None or self._narration_cancel.is_set():
                return
            narration_payload = json.dumps(narration.to_dict(), ensure_ascii=False)
            settings = getattr(self.narrator, "settings", None)
            secret = getattr(settings, "api_key", "") if settings is not None else ""
            if secret and (secret in narration_payload or json.dumps(secret, ensure_ascii=False)[1:-1] in narration_payload):
                return
            if self.store.get_run(run_id) is None:
                return
            self.store.update_run_metadata(run_id, narration_json=narration_payload)
        except Exception:
            return
        finally:
            with self._narration_lock:
                self._narration_tasks.pop(run_id, None)

    def close(self) -> None:
        with self._lifecycle:
            with self._control:
                if self._closed:
                    return
                self._ready = False
                self._narration_cancel.set()
                if self._active is not None and not self._active.sealed:
                    self._active.cancel.set()
                worker = self._worker_thread
                with self._command_lock:
                    self._closed = True
                    if worker is not None:
                        self._commands.put(None)
            if worker is not None:
                worker.join()
            with self._narration_lock:
                pending_threads = list(self._narration_tasks.values())
            deadline = monotonic() + 1.5
            for thread in pending_threads:
                remaining = max(0.0, deadline - monotonic())
                thread.join(timeout=remaining)

    def _work(self, ready: Future) -> None:
        self.worker_thread_id = get_ident()
        try:
            self.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
            # LangGraph can persist pending writes from its internal executor.
            with closing(sqlite3.connect(self.checkpoint_db_path, check_same_thread=False)) as connection:
                saver = SqliteSaver(connection)
                saver.setup()
                self._saver = saver
                builder = _build_core_graph(
                    _CheckpointState, {name: self._stage(name) for name in get_args(StateName)},
                    core_state=self._core_state, clarify=self._clarify,
                )
                builder.add_node("SAVE_SUMMARY", lambda state: {})
                builder.add_edge("SAVE_SUMMARY", END)
                self._graph = builder.compile(checkpointer=saver)
                ready.set_result(None)
                while (command := self._commands.get()) is not None:
                    function, future = command
                    try:
                        result = function()
                    except BaseException as exc:
                        future.set_exception(exc)
                    else:
                        future.set_result(result)
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                raise

    def _dispatch(self, function: Callable) -> Future:
        future = Future()
        with self._command_lock:
            if self._closed:
                raise RuntimeError("Interactive runtime is closed")
            self._commands.put((function, future))
        return future

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _snapshot(self, thread_id: str):
        return self._graph.get_state(self._config(thread_id))

    @staticmethod
    def _matches(snapshot, pending) -> bool:
        return (
            snapshot.config["configurable"].get("checkpoint_id") == pending["checkpoint_id"]
            and any(item.id == pending["interrupt_id"] for item in snapshot.interrupts)
            and "CLARIFY" in snapshot.next
        )

    def _reconcile_interrupts(self) -> None:
        for pending in self.store.list_resuming_interrupts():
            thread_id, interrupt_id = pending["thread_id"], pending["interrupt_id"]
            snapshot = self._snapshot(thread_id)
            if self._matches(snapshot, pending):
                self.store.restore_pending_interrupt(thread_id, interrupt_id)
            else:
                self.store.resolve_interrupt(thread_id, interrupt_id)
            run_id = pending["resume_run_id"]
            if run_id:
                self.store.mark_runs_interrupted([run_id])
        for session in self.store.list_sessions():
            for run in self.store.list_runs_for_session(session["session_id"]):
                status = run["status"]
                if run["thread_id"] is None or status not in {"SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"}:
                    continue
                events = self.store.list_run_events(run["run_id"], session_id=session["session_id"])
                if events and events[-1]["event_type"] == "terminal":
                    continue
                if status == "SUCCEEDED" and run["outcome_kind"] == "clarification":
                    status = "PAUSED"
                    state = "CLARIFY"
                else:
                    state = "FOLLOWUP" if run["route"] == "row_followup" else None
                payload = {"outcome_kind": run["outcome_kind"], "route": run["route"]}
                if run["error_code"] is not None:
                    payload["reason_code"] = run["error_code"]
                if run["failure_stage"] is not None:
                    payload["failure_stage"] = run["failure_stage"]
                if run["verification_level"] is not None:
                    payload["verification_level"] = run["verification_level"]
                self._emit(run["run_id"], "terminal", state, status, {**payload, **_rag_event_fields(run)})

    def _require_ready(self) -> None:
        if not self._ready:
            raise RuntimeNotReadyError("Interactive runtime is unavailable")

    def _load_summary(self, session_id: str, thread_id: str) -> SessionSummary:
        summary = self._filter_summary(self._summary_from_snapshot(session_id, thread_id, self._snapshot(thread_id)))
        self._summary_cache[thread_id] = summary
        return summary

    @staticmethod
    def _summary_from_snapshot(session_id: str, thread_id: str, snapshot) -> SessionSummary:
        return SessionSummary.model_validate(snapshot.values.get("summary") or {
            "session_id": session_id, "thread_id": thread_id,
        })

    def _available_dataset_refs(self, session_id: str, refs: Sequence[DatasetPointer]) -> list[DatasetPointer]:
        if not refs:
            return []
        latest = {row["dataset_id"]: row for row in self.store.list_latest_datasets_for_session(session_id)}
        available = []
        for ref in refs:
            row = latest.get(ref.dataset_id)
            if row is not None and row["version"] != ref.version:
                row = self.store.get_dataset(session_id, ref.dataset_id, ref.version)
            if (
                row is not None
                and (row["sha256"], row["sheet"], row["parser_profile_id"])
                == (ref.sha256, ref.sheet, ref.parser_profile_id)
                and row["header_row"] == ref.header_row
                and json.loads(row["text_columns_json"]) == ref.text_columns
                and row["published_at_column"] == ref.published_at_column
            ):
                available.append(ref)
        return available

    def _filter_summary(self, summary: SessionSummary) -> SessionSummary:
        refs = self._available_dataset_refs(summary.session_id, summary.active_datasets)
        pointers = []
        for pointer in summary.published_artifacts:
            run = self.store.get_run(pointer.run_id)
            if (run is None or run["session_id"] != summary.session_id or run["status"] != "SUCCEEDED"
                    or not run["published_dir"]):
                continue
            artifacts = {row["name"]: row["sha256"] for row in self.store.list_artifacts(pointer.run_id)}
            required = {"manifest.json", "replay.json"}
            if pointer.chart_ids:
                required.update({"plot-data.json", "chart.png"})
            elif pointer.table_ids:
                required.add("table.json")
            if required <= artifacts.keys() and artifacts["manifest.json"] == pointer.result_sha256:
                pointers.append(pointer)
        updates = {"active_datasets": refs, "published_artifacts": pointers}
        if refs != summary.active_datasets or (
            summary.last_basis_run_id is not None
            and all(pointer.run_id != summary.last_basis_run_id for pointer in pointers)
        ):
            updates.update(last_basis_card=None, last_basis_run_id=None, confirmed_clarifications={})
        return summary.model_copy(update=updates)

    def _prune_checkpoint_summary(self, session_id: str, thread_id: str) -> None:
        snapshot = self._snapshot(thread_id)
        # The pending interrupt registry references this exact checkpoint ID.
        if snapshot.next or not snapshot.values.get("summary"):
            return
        summary = self._summary_from_snapshot(session_id, thread_id, snapshot)
        filtered = self._filter_summary(summary)
        if filtered != summary:
            self._graph.update_state(
                self._config(thread_id), {"summary": filtered.model_dump(mode="json")}, as_node="SAVE_SUMMARY",
            )
        self._summary_cache[thread_id] = filtered

    def get_session_summary(self, session_id: str, thread_id: str) -> SessionSummary:
        with self._control:
            self._require_ready()
            owner = self.store.get_session_by_thread(thread_id)
            if owner is None:
                raise LookupError("Thread was not found")
            if owner["session_id"] != session_id:
                raise PermissionError("Thread belongs to another session")
            if self._active is not None:
                cached = self._summary_cache.get(thread_id) or SessionSummary(
                    session_id=session_id, thread_id=thread_id,
                )
                return self._filter_summary(cached)
            future = self._dispatch(lambda: self._load_summary(session_id, thread_id))
        return future.result()

    def _session(self, session_id: str, thread_id: str | None = None) -> str:
        _SESSION_IDENTIFIER.validate_python(session_id)
        if thread_id is not None:
            _SESSION_IDENTIFIER.validate_python(thread_id)
        return self.store.create_or_get_session(session_id, thread_id=thread_id)["thread_id"]

    def _guard_pending(self, session_id: str, thread_id: str) -> None:
        row = self.store.get_pending_interrupt(thread_id, session_id=session_id)
        if row is not None and row["status"] in _PENDING:
            raise PendingClarificationError("The thread has a pending clarification")

    def _admit(self, session_id: str, thread_id: str, kind: str) -> _Job:
        run_id = f"run_{uuid4().hex}"
        return _Job(run_id, session_id, thread_id, self.execution_slot.try_acquire(run_id, kind))

    def _launch(self, job: _Job, perform: Callable[[], RunResult]) -> RunHandle:
        # Active-job changes hold both locks so event subscribers can read under the condition alone.
        with self._events:
            future = self._dispatch(lambda: self._execute(job, perform))
            self._active = job
        return RunHandle(job.run_id, future)

    def _retrieve_rag_excerpts(self, question: str) -> tuple[dict[str, str], ...]:
        if self.rag_retriever is None:
            raise RagQueryError("Offline dictionary RAG is not loaded")
        return tuple(hit.to_excerpt() for hit in self.rag_retriever.retrieve(question, top_k=3))

    def list_session_metrics(self, session_id: str) -> list[MetricDefinition]:
        return [MetricDefinition.model_validate(item) for item in self.store.list_session_metrics(session_id)]

    def upsert_session_metric(
        self, session_id: str, metric_id: str, definition: MetricDefinitionInput,
    ) -> MetricDefinition:
        validated = MetricDefinition.model_validate({
            **definition.model_dump(mode="json"),
            "metric_id": metric_id,
            "scope": "session",
        })
        saved = self.store.upsert_session_metric(session_id, validated.metric_id, validated.model_dump(mode="json"))
        return MetricDefinition.model_validate(saved)

    def delete_session_metric(self, session_id: str, metric_id: str) -> bool:
        return self.store.delete_session_metric(session_id, metric_id)

    def get_workspace_preferences(self) -> WorkspacePreferences:
        stored = self.store.get_workspace_preferences()
        if stored is None:
            return WorkspacePreferences()
        return WorkspacePreferences.model_validate(stored)

    def update_workspace_preferences(self, prefs: WorkspacePreferencesInput) -> WorkspacePreferences:
        validated = WorkspacePreferencesInput.model_validate(prefs)
        saved = self.store.save_workspace_preferences(validated.model_dump(mode="json"))
        return WorkspacePreferences.model_validate(saved)

    def apply_metric_preset(self, session_id: str, pack_id: str) -> list[MetricDefinition]:
        pack = get_preset_pack(pack_id)
        if pack is None:
            raise LookupError("Semantic preset pack was not found")
        applied: list[MetricDefinition] = []
        for metric in pack.metrics:
            saved = self.store.upsert_session_metric(
                session_id,
                metric.metric_id,
                {**metric.model_dump(mode="json"), "scope": "session"},
            )
            applied.append(MetricDefinition.model_validate(saved))
        return applied

    def _retrieve_semantic_excerpts(
        self, session_id: str, question: str, *, is_investigation: bool = False,
    ) -> tuple[dict[str, str], ...]:
        try:
            metrics = self.list_session_metrics(session_id)
        except LookupError:
            return ()
        if not metrics:
            return ()
        return build_semantic_excerpts(
            question,
            metrics,
            max_matches=4,
            include_session_context_on_broad_query=is_investigation,
        )

    def _submit_guidance(
        self, session_id: str, thread_id: str, question: str, refs: Sequence[DatasetPointer] | None,
    ) -> RunHandle:
        latest = refs is None
        if refs is None:
            refs = self.get_session_summary(session_id, thread_id).active_datasets
        with self._control:
            self._require_ready()
            session = self.store.get_session(session_id)
            if session is None or session["thread_id"] != thread_id:
                raise LookupError("Session is no longer available")
            self._guard_pending(session_id, thread_id)
            records = self._records(session_id, refs, latest=latest) if refs else []
            datasets = []
            for record in records:
                row = self.store.get_dataset_for_session(session_id, record.dataset_id, record.version)
                datasets.append((
                    row["original_name"] or record.dataset_id, cached_dataset_profile(self.store, record.dataset),
                ))
            reply = guidance_reply(datasets)
            run_id = f"run_{uuid4().hex}"
            self.store.create_guidance_run(
                run_id, session_id=session_id, thread_id=thread_id, question=question, guidance=reply,
            )
        future: Future[RunResult] = Future()
        future.set_result(reply)
        return RunHandle(run_id, future, guidance=reply)

    def submit_run(
        self, session_id: str, thread_id: str | None = None, *, question: str,
        dataset_records: Sequence[DatasetRecord | DatasetPointer] | None = None,
        authorized_python_approvals: frozenset[str] = frozenset(),
        authorized_period_end_overrides: frozenset[str] = frozenset(),
        parent_run_id: str | None = None,
        rag_excerpts: Sequence[dict[str, str]] = (),
        rag_enabled: bool = False,
        authorize_python: bool = False,
        replay_plan: PlanOut | PythonIntent | None = None,
    ) -> RunHandle:
        question = _QUESTION.validate_python(question)
        refs = None if dataset_records is None else tuple(
            self._pointer(item) if isinstance(item, DatasetRecord) else DatasetPointer.model_validate(item)
            for item in dataset_records
        )
        guidance = replay_plan is None and parent_run_id is None and is_guidance_question(question)
        with self._control:
            self._require_ready()
            thread_id = self._session(session_id, thread_id)
            self._guard_pending(session_id, thread_id)
            if not guidance and refs == ():
                raise ValueError("请先上传表格或选择一个示例场景，再发送分析问题")
            if parent_run_id is not None:
                self.store.get_run_for_session(parent_run_id, session_id)
            job = None if guidance else self._admit(session_id, thread_id, "run")
        if job is None:
            return self._submit_guidance(session_id, thread_id, question, refs)
        try:
            registered_refs = refs
            if registered_refs is None:
                summary = self._dispatch(lambda: self._load_summary(session_id, thread_id)).result()
                registered_refs = summary.active_datasets
            if authorize_python:
                authorized_python_approvals = frozenset({f"approval_{job.run_id}"})
            can_investigate = (
                replay_plan is None
                and parent_run_id is None
                and is_investigation_question(question)
                and (
                    self._investigation_proposer is not None
                    or (
                        getattr(self.planner, "client", None) is not None
                        and getattr(self.planner, "settings", None) is not None
                        and bool(self.planner.settings.enabled)
                    )
                )
            )
            effective_excerpts = ()
            if replay_plan is None:
                semantic_excerpts = self._retrieve_semantic_excerpts(
                    session_id, question, is_investigation=can_investigate,
                )
                dict_excerpts: tuple[dict[str, str], ...] = ()
                if self._context_arg == "turn_context" or can_investigate:
                    dict_excerpts = tuple(dict(excerpt) for excerpt in rag_excerpts)
                    if rag_enabled and not dict_excerpts and self.rag_retriever is not None:
                        dict_excerpts = self._retrieve_rag_excerpts(question)
                    elif rag_enabled and not dict_excerpts and self._context_arg == "turn_context":
                        dict_excerpts = self._retrieve_rag_excerpts(question)
                effective_excerpts = merge_rag_excerpts(semantic_excerpts, dict_excerpts, limit=8)
            options = _RunOptions(
                authorized_python_approvals=frozenset(authorized_python_approvals),
                authorized_period_end_overrides=frozenset(authorized_period_end_overrides),
                rag_excerpts=effective_excerpts,
                rag_enabled=rag_enabled,
                replay_plan=replay_plan.model_copy(deep=True) if replay_plan is not None else None,
            )
            with self._control:
                self._require_ready()
                self._guard_pending(session_id, thread_id)
                if refs is None:
                    registered_refs = self._available_dataset_refs(session_id, registered_refs)
                if not registered_refs:
                    raise ValueError("请先上传表格或选择一个示例场景，再发送分析问题")
                self.store.create_run(
                    job.run_id, session_id=session_id, thread_id=thread_id, question=question,
                    parent_run_id=parent_run_id, dataset_ids=(ref.dataset_id for ref in registered_refs),
                )
                try:
                    if can_investigate:
                        return self._launch(
                            job,
                            lambda: self._run_investigation(job, question, refs, options=options),
                        )
                    return self._launch(job, lambda: self._run_graph(job, question, refs, options=options))
                except BaseException:
                    self.store.finish_run(job.run_id, "FAILED", "INFRA_ERROR", "Interactive run did not launch")
                    raise
        except BaseException:
            job.lease.release()
            raise

    def resume_clarification(
        self, thread_id: str, *, session_id: str, interrupt_id: str, response: ClarificationResponse,
        rag_enabled: bool | None = None, authorize_python: bool = False,
    ) -> RunHandle:
        response = ClarificationResponse.model_validate(response)
        with self._control:
            self._require_ready()
            pending = self.store.get_pending_interrupt(thread_id, session_id=session_id)
            if pending is None:
                raise LookupError("No pending clarification for thread")
            if pending["interrupt_id"] != interrupt_id or pending["status"] != "PENDING":
                raise InterruptConflictError("Clarification is no longer pending")
            prompt = ClarificationPrompt.model_validate_json(pending["prompt_json"])
            values = self._clarification_values(prompt, response)
            refs = tuple(DatasetPointer.model_validate(d) for d in json.loads(pending["dataset_refs_json"]))
            job = self._admit(session_id, thread_id, "resume")
            try:
                use_rag = bool(pending["rag_enabled"]) if rag_enabled is None else rag_enabled
                semantic_excerpts = self._retrieve_semantic_excerpts(session_id, pending["question"])
                dict_excerpts = (
                    self._retrieve_rag_excerpts(pending["question"])
                    if use_rag and self._context_arg == "turn_context" else ()
                )
                excerpts = merge_rag_excerpts(semantic_excerpts, dict_excerpts, limit=8)
                approvals = frozenset({f"approval_{job.run_id}"}) if authorize_python else frozenset()
                options = _RunOptions(
                    rag_enabled=use_rag, rag_excerpts=excerpts, authorized_python_approvals=approvals,
                )
                self.store.claim_interrupt_resume(
                    thread_id, session_id=session_id, interrupt_id=interrupt_id, resume_run_id=job.run_id,
                )
                try:
                    return self._launch(
                        job, lambda: self._run_graph(job, pending["question"], refs, pending, values, options=options),
                    )
                except BaseException:
                    self.store.restore_pending_interrupt(thread_id, interrupt_id)
                    self.store.finish_run(job.run_id, "FAILED", "INFRA_ERROR", "Interactive resume did not launch")
                    raise
            except BaseException:
                job.lease.release()
                raise

    @staticmethod
    def _clarification_values(prompt: ClarificationPrompt, response: ClarificationResponse) -> dict[str, str]:
        values = dict(response.clarifications)
        if response.selected_option is not None:
            if len(prompt.clarification_fields) != 1 or response.selected_option not in {o.id for o in prompt.options}:
                raise ValueError("Selected option is unavailable for this clarification")
            key = prompt.clarification_fields[0]
            if key in values and values[key] != response.selected_option:
                raise ValueError("Clarification value conflicts with the selected option")
            values[key] = response.selected_option
        if set(values) != set(prompt.clarification_fields):
            raise ValueError("Clarifications must answer exactly the requested fields")
        if len(prompt.clarification_fields) == 1 and prompt.options and prompt.clarification_fields[0] == _DISCLOSURE_FIELD:
            if values[prompt.clarification_fields[0]] not in {option.id for option in prompt.options}:
                raise ValueError("Selected option is unavailable for this clarification")
        return values

    def cancel_clarification(self, thread_id: str, *, session_id: str, interrupt_id: str | None = None):
        with self._control:
            self._require_ready()
            return self.store.cancel_pending_interrupt(thread_id, session_id=session_id, interrupt_id=interrupt_id)

    def submit_row_followup(self, session_id: str, thread_id: str, request: RowFollowupRequest) -> RunHandle:
        request = RowFollowupRequest.model_validate(request)
        with self._control:
            self._require_ready()
            self._session(session_id, thread_id)
            self._guard_pending(session_id, thread_id)
            self.store.get_run_for_session(request.run_id, session_id)
            job = self._admit(session_id, thread_id, "row_followup")
            try:
                self.store.create_run(
                    job.run_id, session_id=session_id, thread_id=thread_id, question=request.question,
                    parent_run_id=request.run_id, route="row_followup",
                )
                return self._launch(job, lambda: self._followup(job, request))
            except BaseException:
                job.lease.release()
                raise

    def cancel_run(self, run_id: str, *, session_id: str) -> bool:
        with self._control:
            self.store.get_run_for_session(run_id, session_id)
            job = self._active
            if job is None or job.run_id != run_id or job.sealed:
                return False
            job.cancel.set()
            return True

    def _seal(self, job: _Job) -> bool:
        with self._control:
            job.sealed = True
            return job.cancel.is_set()

    def _emit(self, run_id: str, event_type: str, state: str | None, status: str, payload: dict) -> None:
        with self._events:
            self.store.append_run_event(run_id, event_type=event_type, state=state, status=status, payload=payload)
            self._events.notify_all()

    def subscribe_events(
        self, run_id: str, *, session_id: str, after_seq: int = 0, stop: Event | None = None,
    ) -> Iterator[dict]:
        self.store.get_run_for_session(run_id, session_id)
        while stop is None or not stop.is_set():
            with self._events:
                events = self.store.list_run_events(run_id, session_id=session_id, after_seq=after_seq)
                if not events:
                    run = self.store.get_run_for_session(run_id, session_id)
                    active = self._active is not None and self._active.run_id == run_id
                    if not active and run["status"] != "RUNNING":
                        return
                    self._events.wait(timeout=None if stop is None else 0.25)
                    continue
            for event in events:
                if stop is not None and stop.is_set():
                    return
                yield event
                after_seq = event["event_seq"]
                if event["event_type"] == "terminal":
                    return

    def _execute(self, job: _Job, perform: Callable[[], RunResult]) -> RunResult:
        try:
            return perform()
        except Exception as exc:
            cancelled = self._seal(job)
            run = self.store.get_run_for_session(job.run_id, job.session_id)
            if run["status"] == "SUCCEEDED":
                kind = run["outcome_kind"]
                payload = {"outcome_kind": kind, "route": run["route"], **_rag_event_fields(run)}
                if run["published_dir"] and run["answer_json"]:
                    payload.update(
                        result_id=json.loads(run["answer_json"])["published"]["result_id"],
                        verification_level=run["verification_level"],
                    )
                status = "PAUSED" if kind == "clarification" else "SUCCEEDED"
                self._emit(job.run_id, "terminal", None, status, payload)
                raise
            status = "CANCELLED" if cancelled else "FAILED"
            if cancelled:
                code = "CANCELLED"
            elif run["status"] == "INTERRUPTED":
                status = code = "INTERRUPTED"
            elif isinstance(exc, VerificationError):
                code = exc.code
            elif isinstance(exc, PermissionError):
                code = "POLICY_DENIED"
            elif isinstance(exc, (ValueError, LookupError)):
                code = "INPUT_INVALID"
            else:
                code = "INFRA_ERROR"
            if run["status"] == "RUNNING" or status == "CANCELLED":
                self.store.update_run_outcome(
                    job.run_id, status, code, "Interactive run did not complete", expected_status=run["status"],
                )
            self._emit(job.run_id, "terminal", None, status, {"reason_code": code, **_rag_event_fields(run)})
            raise
        finally:
            pending_narration = job.pending_narration
            job.pending_narration = None
            with self._control:
                with self._events:
                    self._active = None
                    if job.cleanup_confirmed:
                        job.lease.release()
                    else:
                        self._ready = False
                        self._unclean_lease = job.lease
                    self._events.notify_all()
            if pending_narration is not None and not self._closed:
                self._start_narration(pending_narration)

    def _followup(self, job: _Job, request: RowFollowupRequest) -> RowEvidenceResult:
        now = datetime.now(UTC).isoformat()
        trace = TraceWriter(self.logs_root, trace_id=f"trace_{uuid4().hex}", run_id=job.run_id)
        self.store.update_run_metadata(job.run_id, trace_path=trace.path)
        trace_fields = dict(
            plan_retry_count=0, reason_code=None, route=None, started_at_utc=now,
            duration_ms=None, container_triggered=False, image_digest=None, model_call_count=0,
        )
        trace.write(state="FOLLOWUP", event="enter", status="running", verification_level=None, **trace_fields)
        self._emit(job.run_id, "enter", "FOLLOWUP", "running", {})
        result = inspect_published_row_evidence(self.store, session_id=job.session_id, request=request)
        if self._seal(job):
            raise RuntimeError("Run cancelled")
        self.store.update_run_metadata(
            job.run_id, verification_level=result.verification_level, outcome_kind="row_followup",
            answer_json=result.model_dump_json(),
        )
        self.store.finish_run(job.run_id, "SUCCEEDED")
        trace.write(
            state="FOLLOWUP", event="terminal", status="completed",
            verification_level=result.verification_level, **trace_fields,
        )
        self._emit(job.run_id, "terminal", "FOLLOWUP", "SUCCEEDED", {
            "source_run_id": request.run_id, "result_id": result.answer.published.result_id,
            "container_triggered": False, "model_call_count": 0, "outcome_kind": "row_followup",
        })
        return result

    @staticmethod
    def _pointer(record: DatasetRecord) -> DatasetPointer:
        return DatasetPointer(
            dataset_id=record.dataset_id, version=record.version, sha256=record.sha256, sheet=record.sheet,
            parser_profile_id=record.parser_profile_id,
            header_row=record.header_row, text_columns=list(record.text_columns),
            published_at_column=record.published_at_column,
        )

    def _records(
        self, session_id: str, refs: Sequence[DatasetPointer], *, latest: bool,
    ) -> list[DatasetRecord]:
        if not 1 <= len(refs) <= 2 or len({r.dataset_id for r in refs}) != len(refs):
            raise ValueError("Select one or two distinct datasets")
        records = []
        for ref in refs:
            row = self.store.get_dataset(session_id, ref.dataset_id, None if latest else ref.version)
            if row is None:
                raise PermissionError("Dataset version is not authorized for this session")
            record = DatasetRecord(
                dataset=Dataset(
                    id=row["dataset_id"], sha256=row["sha256"], sheet=row["sheet"],
                    parser_profile_id=row["parser_profile_id"],
                    header_row=row["header_row"], text_columns=json.loads(row["text_columns_json"]),
                    published_at_column=row["published_at_column"],
                ),
                version=row["version"],
                stored_path=Path(row["stored_path"]), byte_size=row["byte_size"],
            )
            if (not latest or row["version"] == ref.version) and self._pointer(record) != ref:
                raise PermissionError("Registered dataset identity changed")
            records.append(record)
        return records

    def _load_recent_turns(
        self, session_id: str, current_run_id: str, records: Sequence[DatasetRecord],
    ) -> list[TurnMemory]:
        active_dataset_ids = {record.dataset_id for record in records}
        runs = list(islice((
            run for run in self.store.list_runs_for_session(session_id)
            if run["run_id"] != current_run_id
            and run["status"] in {"SUCCEEDED", "FAILED"}
            and run["question"]
            and (run["dataset_id"] is None or not active_dataset_ids or run["dataset_id"] in active_dataset_ids)
        ), 6))
        current = {(record.dataset_id, record.version): record.dataset for record in records}
        label_cache: dict[tuple[str, int], dict[str, str]] = {}
        turns = []
        for run in reversed(runs):
            question = run["question"][:256]
            kind = run["outcome_kind"]
            if run["status"] == "FAILED":
                code = run["error_code"] or "unknown"
                turns.append(TurnMemory(question=question, status="failed", summary=f"failed({code})"))
                continue
            if kind == "clarification":
                fields = []
                if run["answer_json"]:
                    try:
                        answer = BoundaryAnswer.model_validate_json(run["answer_json"])
                        fields = answer.details.clarification_fields or []
                    except ValidationError:
                        pass
                summary = "asked clarification: " + ", ".join(fields) if fields else "asked clarification"
                turns.append(TurnMemory(
                    question=question, status="clarification", output_kind="clarification", summary=summary[:320],
                ))
                continue
            if kind == "investigation":
                inv_summary: str | None = None
                if run["answer_json"]:
                    try:
                        report = InvestigationReport.model_validate_json(run["answer_json"])
                        inv_summary = f"多步归因：{report.headline}；{report.summary}"
                    except ValidationError:
                        pass
                summary = inv_summary or "multi_step_investigation"
                turns.append(TurnMemory(
                    question=question, status="completed", output_kind="investigation",
                    summary=summary if len(summary) <= 320 else summary[:319] + "…",
                ))
                continue
            if kind == "guidance":
                guidance_text: str | None = None
                if run["answer_json"]:
                    try:
                        decoded = json.loads(run["answer_json"])
                        if isinstance(decoded, str) and decoded.strip():
                            guidance_text = decoded.strip()
                    except (TypeError, ValueError):
                        pass
                summary = guidance_text or ("table_overview" if run["dataset_id"] else "greeting")
                turns.append(TurnMemory(
                    question=question, status="guidance", output_kind="guidance",
                    summary=summary if len(summary) <= 320 else summary[:319] + "…",
                ))
                continue
            output_kind, summary = None, "empty(no_matching_rows)" if kind == "empty" else None
            if run["published_dir"] and run["verification_level"]:
                try:
                    artifacts = self.store.list_artifacts_for_session(run["run_id"], session_id)
                    entry = next((artifact for artifact in artifacts if artifact["name"] == "replay.json"), None)
                    replay = _json_object(_read_verified(run, entry)) if entry is not None else {}
                    if replay.get("run_id") == run["run_id"] and replay.get("verification_level") == run["verification_level"]:
                        plan = PlanOut.model_validate(replay["plan"]) if "plan" in replay else PythonIntent.model_validate(replay["intent"])
                        labels = {}
                        for dataset in replay["datasets"]:
                            pointer = DatasetPointer.model_validate({
                                "dataset_id" if key == "id" else key: value for key, value in dataset.items()
                            })
                            key = (pointer.dataset_id, pointer.version)
                            if key not in label_cache:
                                profile = cached_dataset_profile(self.store, current.get(key, pointer))
                                label_cache[key] = {col.id: col.label for col in profile.columns if col.label} if profile else {}
                            labels[pointer.dataset_id] = label_cache[key]
                        details = summarize_turn_plan(plan, labels)
                        output_kind = plan.result.kind
                        summary = f"{summary} {details}" if summary else details
                except (KeyError, LookupError, PermissionError, TypeError, ValidationError, VerificationError):
                    pass
            turns.append(TurnMemory(
                question=question, status=kind or "completed", output_kind=output_kind,
                summary=summary if summary is None or len(summary) <= 320 else summary[:319] + "…",
            ))
        return turns

    def _core_state(self, state: _CheckpointState) -> _State:
        return self._invocations[state["run_id"]].state

    @staticmethod
    def _plan_disclosure_clarification(turn: _Invocation) -> _CheckpointState:
        state = turn.state
        if not turn.allow_disclosure_clarification or state.get("pending_retry") or _needs_clarification(state):
            return {}
        failure = state.get("failure")
        cutoff_failure = (
            failure is not None
            and failure.code == "POLICY_DENIED"
            and f"[{NO_FILING_AT_CUTOFF_PUBLISHED_AT}]" in failure.hint
        )
        if failure is not None and not cutoff_failure:
            return {}

        plan_in = state["plan_in"]
        profiles = state["profiles"]
        financial_datasets = {
            dataset_id for dataset_id, profile in profiles.items() if _has_financial_disclosure_signal(profile)
        }
        eligible = set()
        excluded_columns: dict[str, set[str]] = {}
        if cutoff_failure:
            eligible = set(financial_datasets)
        elif (validated := state.get("validated_plan")) is not None:
            plan = validated.plan
            dependencies = validated.step_datasets
            steps = _reachable_steps(plan)
            output_datasets = dependencies[plan.result.source]
            left_datasets, right_datasets = set(), set()
            for step in steps:
                if step.op == "align":
                    left_datasets.update(dependencies[step.inputs[0]])
                    right_datasets.update(dependencies[step.inputs[1]])
            left_observations = left_datasets - right_datasets - financial_datasets
            eligible.update(output_datasets & financial_datasets)
            for step in steps:
                if step.op == "period_shift":
                    source = step.inputs[0]
                    period_column = step.options.period_shift.period_column
                    origin = validated.step_origins[source].get(period_column)
                    eligible.update(dependencies[source] - left_observations)
                    if origin is not None:
                        dataset_id, column_id = origin
                        eligible.add(dataset_id)
                        excluded_columns.setdefault(dataset_id, set()).add(column_id)
        elif state.get("validated_intent") is not None:
            eligible = set(financial_datasets)

        for dataset in plan_in.ctx.datasets:
            if dataset.id not in eligible or dataset.id in turn.disclosure_confirmations:
                continue
            profile = profiles[dataset.id]
            if resolve_disclosure_column(profile.columns, dataset.published_at_column) is not None:
                continue
            excluded = excluded_columns.get(dataset.id, set())
            columns = [
                column for column in profile.columns
                if column.kind in _DATE_KINDS and not is_period_end_label(column.label) and column.id not in excluded
            ]
            if not columns:
                continue
            options = [
                ClarificationOption(
                    id=column.id, label=f"{column.label} ({column.id})",
                    impact="将该列冻结为财报披露日期，仅使用当时已公开的数据",
                )
                for column in columns
            ]
            options.append(ClarificationOption(
                id=_SKIP_DISCLOSURE, label="无需按披露日期约束", impact="不绑定披露日期列，直接按原表字段计算",
            ))
            state.pop("failure", None)
            state.pop("validated_plan", None)
            state.pop("validated_intent", None)
            state.update(route="decision", answer=BoundaryAnswer.model_validate({
                "outcome": {"status": "clarification", "reason_code": "ambiguous_metric"},
                "details": {"clarification_fields": [_DISCLOSURE_FIELD]},
                "published": None,
            }))
            return {
                "clarification_fields": [_DISCLOSURE_FIELD], "disclosure_dataset_id": dataset.id,
                "clarification_options": [option.model_dump(mode="json") for option in options],
            }
        return {}

    def _bind_disclosure_column(self, session_id: str, record: DatasetRecord, selected: str) -> DatasetRecord:
        with self.dataset_options_lock(session_id, record.dataset_id):
            pointer = self._pointer(record)
            current, = self._records(session_id, [pointer], latest=True)
            current_pointer = self._pointer(current).model_copy(update={"version": pointer.version})
            if current_pointer == pointer.model_copy(update={"published_at_column": selected}):
                return current
            if current_pointer != pointer:
                raise IntakeError("INPUT_INVALID", "Dataset options changed after the disclosure date clarification")
            candidate = prepare_dataset_options(
                self.store, session_id=session_id, dataset_id=record.dataset_id, published_at_column=selected,
            )
            return register_dataset_options(self.store, session_id=session_id, candidate=candidate)

    def _stage(self, name: StateName) -> Callable[[_CheckpointState], _CheckpointState]:
        def stage(state: _CheckpointState) -> _CheckpointState:
            turn = self._invocations[state["run_id"]]
            try:
                if turn.job.cancel.is_set():
                    turn.state.update(failure=_failure(name, "CANCELLED", "Run cancelled"), last_node=name)
                    return {}
                turn.state = {**turn.state, **turn.handlers[name](turn.state)}
                if name == "PLAN":
                    disclosure = self._plan_disclosure_clarification(turn)
                    if disclosure:
                        return disclosure
                if name == "PLAN" and _needs_clarification(turn.state):
                    fields = list(turn.state["answer"].details.clarification_fields)
                    provider = getattr(self.planner, "clarification_options", None)
                    if provider is not None:
                        params = inspect.signature(provider).parameters
                        if "run_id" in params:
                            options = provider(turn.state["plan_in"].question, fields, run_id=state["run_id"])
                        else:
                            options = provider(turn.state["plan_in"].question, fields)
                    else:
                        options = ()
                    return {
                        "clarification_fields": fields,
                        "clarification_options": [
                            ClarificationOption.model_validate(option).model_dump(mode="json") for option in options
                        ],
                        "clarification_date_range": _profile_date_range(turn.state.get("profiles")),
                    }
            except Exception as exc:
                # Keep exceptions and their traceback out of LangGraph pending writes.
                turn.exception = exc
                turn.state.update(failure=_failure(name, "INFRA_ERROR", "Stage failed"), last_node=name)
            return {}

        return stage

    def _clarify(self, state: _CheckpointState) -> _CheckpointState:
        fields = state["clarification_fields"]
        payload = {
            "source_run_id": state["run_id"], "clarification_fields": fields,
            "prompt_text": _DISCLOSURE_PROMPT if state.get("disclosure_dataset_id") is not None
            else _clarification_prompt_text(fields, date_range=state.get("clarification_date_range")),
            "options": state.get("clarification_options", []),
        }
        resumed_run_id = interrupt(payload)
        turn = self._invocations[resumed_run_id]
        return {
            "run_id": resumed_run_id, "summary": turn.summary.model_dump(mode="json"),
            "clarification_fields": [], "clarification_options": [], "clarification_date_range": None,
            "disclosure_dataset_id": None,
            "disclosure_confirmations": turn.disclosure_confirmations,
        }

    @staticmethod
    def _stage_event(state: str, event: str, status: str, payload: dict) -> None:
        get_stream_writer()({"state": state, "event_type": event, "status": status, "payload": payload})

    def _run_investigation(
        self, job: _Job, question: str, refs: Sequence[DatasetPointer] | None, *, options: _RunOptions = _RunOptions(),
    ) -> InvestigationOutcome:
        now = datetime.now(UTC).isoformat()
        trace = TraceWriter(self.logs_root, trace_id=f"trace_{uuid4().hex}", run_id=job.run_id)
        self.store.update_run_metadata(job.run_id, trace_path=trace.path)
        snapshot = self._snapshot(job.thread_id)
        summary = self._filter_summary(self._summary_from_snapshot(job.session_id, job.thread_id, snapshot))
        records = self._records(job.session_id, summary.active_datasets if refs is None else refs, latest=refs is None)
        pointers = [self._pointer(record) for record in records]
        recent_turns = self._load_recent_turns(job.session_id, job.run_id, records)

        def emit_stage(state: str, event: str, status: str, payload: dict[str, Any]) -> None:
            self._emit(job.run_id, event, state, status, payload)
            trace.write(
                state=state, event=event, status=status, verification_level=None,
                plan_retry_count=0, reason_code=payload.get("reason_code"), route="investigation",
                started_at_utc=now, duration_ms=None, container_triggered=False,
                image_digest=self.image_id, model_call_count=0,
            )

        outcome = run_investigation(
            executor=_RunExecutor(self.executor, job),
            store=self.store,
            image_id=self.image_id,
            session_id=job.session_id,
            run_id=job.run_id,
            question=question,
            dataset_records=records,
            published_root=self.published_root,
            inputs_root=self.inputs_root,
            llm_client=getattr(self.planner, "client", None),
            llm_settings=getattr(self.planner, "settings", None),
            budget_config=self._graph_options.get("budget_config"),
            recent_turns=recent_turns,
            stage_event=emit_stage,
            cancel=job.cancel,
            deadline_monotonic=monotonic() + 180.0,
            step_proposer=self._investigation_proposer,
            codegen_provider=self._graph_options.get("codegen"),
            authorized_python_approvals=options.authorized_python_approvals,
            rag_excerpts=options.rag_excerpts,
            user_preferences=preferences_to_prompt_dict(self.get_workspace_preferences()),
        )
        if outcome.failure is not None or outcome.report is None:
            status = "CANCELLED" if job.cancel.is_set() else "FAILED"
            code = outcome.failure.code if outcome.failure is not None else "SCHEMA_INVALID"
            hint = outcome.failure.hint if outcome.failure is not None else "Investigation failed"
            self.store.update_run_metadata(
                job.run_id, route="investigation", outcome_kind="failure",
                failure_stage=outcome.failure_stage,
                input_refs_json=json.dumps([pointer.model_dump(mode="json") for pointer in pointers]),
            )
            self.store.finish_run(job.run_id, status, code, hint)
            self._emit(job.run_id, "terminal", "INVESTIGATE", status, {
                "outcome_kind": "failure", "route": "investigation", "reason_code": code,
                "failure_stage": outcome.failure_stage,
                "container_triggered": outcome.container_triggered,
                "model_call_count": outcome.model_call_count,
                "plan_retry_count": outcome.plan_retry_count,
            })
            return outcome

        if self._seal(job):
            self.store.finish_run(job.run_id, "CANCELLED", "CANCELLED", "Run cancelled")
            self._emit(job.run_id, "terminal", "INVESTIGATE", "CANCELLED", {
                "outcome_kind": "failure", "route": "investigation", "reason_code": "CANCELLED",
            })
            return InvestigationOutcome(
                run_id=job.run_id, failure=Failure(code="CANCELLED", hint="Run cancelled"),
                failure_stage="INVESTIGATE", container_triggered=outcome.container_triggered,
                model_call_count=outcome.model_call_count, dsl_run_count=outcome.dsl_run_count,
                plan_retry_count=outcome.plan_retry_count,
            )

        inv_rag_sources = list(outcome.report.rag_sources)
        inv_rag_sources_json = json.dumps(inv_rag_sources, ensure_ascii=False) if inv_rag_sources else None
        self.store.update_run_metadata(
            job.run_id,
            route="investigation",
            verification_level=outcome.report.verification_level,
            outcome_kind="investigation",
            answer_json=outcome.report.model_dump_json(),
            rag_sources_json=inv_rag_sources_json,
        )
        self.store.finish_run(job.run_id, "SUCCEEDED")
        self._emit(job.run_id, "terminal", "INVESTIGATE", "SUCCEEDED", {
            "outcome_kind": "investigation",
            "route": "investigation",
            "verification_level": outcome.report.verification_level,
            "container_triggered": outcome.container_triggered,
            "model_call_count": outcome.model_call_count,
            "plan_retry_count": outcome.plan_retry_count,
            "completed_steps": len([s for s in outcome.report.steps if s.status != "failed"]),
            "headline": outcome.report.headline,
            **({"rag_sources": inv_rag_sources} if inv_rag_sources else {}),
        })
        return outcome

    def _run_graph(
        self, job: _Job, question: str, refs: Sequence[DatasetPointer] | None,
        pending=None, values: dict[str, str] | None = None, *, options: _RunOptions = _RunOptions(),
    ) -> GraphRunOutcome:
        config = self._config(job.thread_id)
        paused = None
        route = None
        resume_finalized = False

        def drive(handlers: dict, initial: _State) -> _State:
            nonlocal paused, route, resume_finalized
            turn = _Invocation(job, handlers, initial, summary, options.replay_plan is None, disclosure_confirmations)
            self._invocations[job.run_id] = turn
            try:
                graph_input = {
                    "run_id": job.run_id, "summary": summary.model_dump(mode="json"),
                    "clarification_fields": [], "clarification_options": [],
                    "disclosure_dataset_id": None, "disclosure_confirmations": disclosure_confirmations,
                }
                if pending is not None:
                    graph_input = Command(resume={pending["interrupt_id"]: job.run_id})
                for chunk in self._graph.stream(
                    graph_input, config=config, stream_mode=["updates", "custom"], version="v2", durability="sync",
                ):
                    mode, namespace, data = chunk["type"], chunk["ns"], chunk["data"]
                    if namespace:
                        continue
                    if mode == "custom":
                        if pending is not None and not resume_finalized and not self._matches(
                            self._snapshot(job.thread_id), pending,
                        ):
                            self.store.resolve_interrupt(job.thread_id, pending["interrupt_id"])
                            resume_finalized = True
                        self._emit(job.run_id, **data)
                    elif mode == "updates" and "CLARIFY" in data:
                        self._emit(job.run_id, "exit", "CLARIFY", "completed", {"source_run_id": pending["source_run_id"]})
                    elif mode == "updates" and "__interrupt__" in data:
                        paused, = data["__interrupt__"]
                route = turn.state.get("route")
                if turn.exception is not None:
                    raise turn.exception
                return turn.state
            finally:
                del self._invocations[job.run_id]

        try:
            snapshot = self._snapshot(job.thread_id)
            if pending is not None and not self._matches(snapshot, pending):
                raise InterruptConflictError("Clarification checkpoint no longer matches")
            summary = self._filter_summary(self._summary_from_snapshot(job.session_id, job.thread_id, snapshot))
            records = self._records(job.session_id, summary.active_datasets if refs is None else refs, latest=refs is None)
            disclosure_dataset_id = snapshot.values.get("disclosure_dataset_id") if pending is not None else None
            selected = values.get(_DISCLOSURE_FIELD) if values and disclosure_dataset_id is not None else None
            if selected is not None and selected != _SKIP_DISCLOSURE:
                records = [
                    self._bind_disclosure_column(job.session_id, record, selected)
                    if record.dataset_id == disclosure_dataset_id else record
                    for record in records
                ]
            pointers = [self._pointer(record) for record in records]
            previous_skips = snapshot.values.get("disclosure_confirmations", {})
            disclosure_confirmations = {
                pointer.dataset_id: pointer.version for pointer in pointers
                if previous_skips.get(pointer.dataset_id) == pointer.version
                or (pointer.dataset_id == disclosure_dataset_id and selected == _SKIP_DISCLOSURE)
            }
            updates = {"active_datasets": [item.model_dump() for item in pointers]}
            if pointers != summary.active_datasets:
                updates.update(last_basis_card=None, last_basis_run_id=None, confirmed_clarifications={})
            prior_confirmed = dict(updates.get("confirmed_clarifications", summary.confirmed_clarifications))
            if pending is None and not values:
                prior_confirmed = {
                    key: value for key, value in prior_confirmed.items() if key not in _TURN_SCOPED_CLARIFICATION_KEYS
                }
                updates["confirmed_clarifications"] = prior_confirmed
            if disclosure_confirmations or values:
                confirmations = dict(prior_confirmed)
                if disclosure_confirmations:
                    confirmations.setdefault(_DISCLOSURE_FIELD, _SKIP_DISCLOSURE)
                confirmations.update(values or {})
                updates["confirmed_clarifications"] = dict(list(confirmations.items())[-16:])
            summary = SessionSummary.model_validate({**summary.model_dump(), **updates})
            context = None
            graph_options = dict(self._graph_options)
            approvals = options.authorized_python_approvals
            if pending is None and not approvals:
                approvals = graph_options.get("authorized_python_approvals", frozenset())
            graph_options["authorized_python_approvals"] = approvals
            if options.authorized_period_end_overrides:
                graph_options["authorized_period_end_overrides"] = options.authorized_period_end_overrides
            planner = self.planner
            if (replay := options.replay_plan) is not None:
                if isinstance(replay, PythonIntent) and approvals:
                    replay = replay.model_copy(update={"approval_id": min(approvals)})
                planner = _BoundPlanner(offline_model_metadata, lambda *args, **kwargs: replay.model_copy(deep=True))
            elif self._planner_takes_approvals:
                budget_serializer = getattr(self.planner, "serialized_request_for_budget", None)
                planner = _BoundPlanner(
                    self.planner.model_metadata,
                    partial(self.planner.propose_plan, authorized_python_approvals=approvals),
                    getattr(self.planner, "consume_last_usage", None),
                    partial(budget_serializer, authorized_python_approvals=approvals)
                    if callable(budget_serializer) else None,
                )
            if options.replay_plan is None and self._context_arg is not None:
                context = {self._context_arg: (
                    build_dynamic_turn_context(
                        summary, rag_excerpts=options.rag_excerpts, prior_plan=load_prior_plan(self.store, summary),
                        recent_turns=self._load_recent_turns(job.session_id, job.run_id, records),
                        user_preferences=preferences_to_prompt_dict(self.get_workspace_preferences()),
                    )
                    if self._context_arg == "turn_context" else summary.model_copy(deep=True)
                )}
            outcome = run_m1_graph(
                executor=_RunExecutor(self.executor, job), store=self.store, image_id=self.image_id, planner=planner,
                session_id=job.session_id, question=question, dataset_records=records, published_root=self.published_root,
                logs_root=self.logs_root, inputs_root=self.inputs_root, run_id=job.run_id,
                _interactive_drive=drive, _planner_context=context, _stage_event=self._stage_event,
                _seal=lambda: self._seal(job), **graph_options,
            )
        finally:
            if pending is not None and not resume_finalized:
                if self._matches(self._snapshot(job.thread_id), pending):
                    self.store.restore_pending_interrupt(job.thread_id, pending["interrupt_id"])
                else:
                    self.store.resolve_interrupt(job.thread_id, pending["interrupt_id"])

        rag_sources = list(outcome.rag_sources)
        rag_sources_json = json.dumps(rag_sources, ensure_ascii=False) if rag_sources else None
        status = "SUCCEEDED"
        payload = {
            "container_triggered": outcome.container_triggered, "model_call_count": outcome.model_call_count,
            "plan_retry_count": outcome.plan_retry_count, "heal_count": outcome.heal_count,
        }
        verification_level = None
        if outcome.failure is not None:
            if pending is not None and values:
                reverted = summary.model_copy(update={"confirmed_clarifications": prior_confirmed})
                self._graph.update_state(
                    config, {"summary": reverted.model_dump(mode="json")}, as_node="SAVE_SUMMARY",
                )
            status = "CANCELLED" if job.cancel.is_set() else "FAILED"
            kind = "failure"
            payload["reason_code"] = outcome.failure.code
            if outcome.failure_stage is not None:
                payload["failure_stage"] = outcome.failure_stage
            run = self.store.get_run(job.run_id)
            if run["status"] != status:
                self.store.update_run_outcome(
                    job.run_id, status, outcome.failure.code, outcome.failure.hint, expected_status=run["status"],
                )
        elif paused is not None:
            kind, status = "clarification", "PAUSED"
            prompt = ClarificationPrompt.model_validate({
                **paused.value, "interrupt_id": paused.id, "thread_id": job.thread_id, "question": question,
                "authorize_python_requested": bool(approvals),
            })
            checkpoint_id = self._snapshot(job.thread_id).config["configurable"]["checkpoint_id"]
            self.store.save_pending_interrupt(
                thread_id=job.thread_id, session_id=job.session_id, interrupt_id=paused.id,
                checkpoint_id=checkpoint_id, source_run_id=job.run_id, question=question,
                dataset_refs=[p.model_dump(mode="json") for p in pointers], prompt=prompt.model_dump(mode="json"),
                rag_enabled=options.rag_enabled,
            )
        elif outcome.guidance is not None:
            kind = "guidance"
            payload["guidance"] = outcome.guidance
        else:
            kind = outcome.answer.outcome.status if hasattr(outcome.answer, "outcome") else outcome.answer.status
            if outcome.bundle is not None:
                pointer = build_published_artifact_pointer(outcome.bundle)
                verification_level = pointer.verification_level
                payload.update(result_id=pointer.result_id, verification_level=verification_level)
                summary = summary.model_copy(update={
                    "last_basis_card": pointer.basis_card, "last_basis_run_id": job.run_id,
                    "published_artifacts": [pointer, *summary.published_artifacts[:9]],
                })
                self._graph.update_state(
                    config, {"summary": summary.model_dump(mode="json")}, as_node="SAVE_SUMMARY",
                )
                # Queue optional post-publication narration to run AFTER publication & slot release.
                if (
                    self.narrator is not None
                    and not job.cancel.is_set()
                    and hasattr(outcome.answer, "blocks")
                ):
                    narration_labels: dict[str, str] = {}
                    for record in records:
                        profile = cached_dataset_profile(self.store, record.dataset)
                        if profile is None:
                            continue
                        for column in profile.columns:
                            label = column.label.strip()
                            if label:
                                narration_labels[f"{record.dataset_id}.{column.id}"] = label
                                if len(records) == 1:
                                    narration_labels[column.id] = label
                    job.pending_narration = {
                        "run_id": job.run_id,
                        "route": route if route in {"dsl", "python"} else None,
                        "question": question,
                        "answer": outcome.answer,
                        "bundle": outcome.bundle,
                        "column_labels": narration_labels,
                    }
        if status != "SUCCEEDED":
            self.store.update_run_metadata(
                job.run_id, route=route, verification_level=verification_level, outcome_kind=kind,
                answer_json=outcome.answer.model_dump_json() if outcome.answer is not None else None,
                trace_path=outcome.trace_path, rag_sources_json=rag_sources_json,
                input_refs_json=json.dumps([pointer.model_dump(mode="json") for pointer in pointers])
                if status == "FAILED" else None,
                failure_stage=outcome.failure_stage,
            )
        if status == "PAUSED":
            self.store.finish_run(job.run_id, "SUCCEEDED")
            self._emit(job.run_id, "clarification", "CLARIFY", "PAUSED", prompt.model_dump(mode="json"))
        self._emit(job.run_id, "terminal", "CLARIFY" if status == "PAUSED" else None, status, {
            **payload, "outcome_kind": kind, "route": route,
            **({"rag_sources": rag_sources} if rag_sources else {}),
        })
        return outcome
