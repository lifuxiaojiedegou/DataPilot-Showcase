"""Session-authorized endpoints for the local web application."""

import json
from pathlib import Path
from sqlite3 import Row
from threading import Event
from typing import Annotated, Any
from uuid import uuid4

from anyio import create_task_group, to_thread
from fastapi import APIRouter, Depends, Query, Request
from pydantic import Field
from starlette.responses import StreamingResponse

from agent_app.interactive.evidence import inspect_published_row_evidence
from agent_app.interactive.guidance import is_guidance_question
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.interactive.schemas import BoundedText, ClarificationResponse, DatasetPointer, RowFollowupRequest
from agent_app.observability import build_observability_summary, summarize_run_telemetry
from agent_app.runtime_core.profile import profile_cache_version
from agent_app.sandbox.executor import SandboxInfraError, SandboxRunnerError
from agent_app.sandbox.profile_runner import run_preview_dataset, run_profile_dataset
from agent_app.schemas.common import Contract, IdStr, Text, unique_ids
from agent_app.schemas.profile import ProfileOut
from agent_app.semantic import (
    MetricDefinitionInput,
    MetricIdStr,
    WorkspacePreferencesInput,
    list_preset_packs,
)
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_dataset, prepare_dataset_options, register_dataset_options
from agent_app.synthesize.brief import BriefFormat, render_run_brief

from .publications import ARTIFACT_MEDIA_TYPES, Publication, artifact_bytes, replay_datasets, replay_plan, run_detail, run_summary
from .scenarios import DEMO_DATA_ROOT, SCENARIOS, SCENARIOS_BY_ID
from .uploads import UploadTooLarge, receive_dataset

router = APIRouter()


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class NewSession(Contract):
    session_id: BoundedText | None = None
    title: BoundedText | None = None


class UpdateSession(Contract):
    title: BoundedText | None = None


class PreviewDatasetOptions(Contract):
    parser_profile_id: str | None = None
    sheet: str | None = None
    max_rows: Annotated[int, Field(ge=1, le=30)] = 15


class UpdateDatasetOptions(Contract):
    parser_profile_id: str | None = None
    sheet: str | None = None
    header_row: Annotated[int, Field(ge=1, le=100)] | None = None
    text_columns: Annotated[list[IdStr], Field(max_length=64)] | None = None
    published_at_column: str | None = None
    auto_profile: bool = True


class NewRun(Contract):
    question: Text
    dataset_ids: Annotated[list[IdStr], Field(max_length=2)] | None = None
    thread_id: BoundedText | None = None
    authorize_python: bool = False
    rag_enabled: bool = False


class NewRowFollowup(Contract):
    run_id: IdStr
    artifact_id: IdStr
    row_key: str | list[Any] | None = None
    row_key_json: str | None = None
    column_id: IdStr | None = None
    question: Text | None = None
    thread_id: BoundedText | None = None


def _parse_row_key_json(value: str) -> str | list[Any]:
    try:
        key = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid row_key_json") from exc
    if not isinstance(key, (str, list)):
        raise ValueError("Invalid row_key_json")
    return key


class Resume(ClarificationResponse):
    interrupt_id: BoundedText
    rag_enabled: bool | None = None
    authorize_python: bool = False


class CancelClarification(Contract):
    interrupt_id: BoundedText | None = None


def _runtime(request: Request) -> InteractiveRuntime:
    runtime = request.app.state.runtime
    if runtime is None or not runtime.ready:
        raise APIError(503, "INFRA_ERROR", "Interactive runtime is not ready")
    return runtime


Runtime = Annotated[InteractiveRuntime, Depends(_runtime)]


def _caller(request: Request, *, query_fallback: bool = False) -> str:
    session_id = request.headers.get("X-Session-Id")
    if session_id is None and query_fallback:
        session_id = request.query_params.get("session_id")
    if session_id is None or len(session_id) > 128 or not session_id.strip():
        raise PermissionError("A valid session ID is required")
    return session_id


def _session(store: RunStore, session_id: str) -> Row:
    session = store.get_session(session_id)
    if session is None:
        raise LookupError("Unknown session")
    return session


def _owned_session(session_id: str, request: Request, runtime: Runtime) -> Row:
    if _caller(request) != session_id:
        raise PermissionError("Session belongs to a different caller")
    return _session(runtime.store, session_id)


OwnedSession = Annotated[Row, Depends(_owned_session)]


def _owned_thread(store: RunStore, thread_id: str, session_id: str) -> Row:
    session = store.get_session_by_thread(thread_id)
    if session is None:
        raise LookupError("Unknown thread")
    if session["session_id"] != session_id:
        raise PermissionError("Thread belongs to another session")
    return session


def _thread_id(session: Row, requested: str | None, store: RunStore) -> str:
    return session["thread_id"] if requested is None else _owned_thread(store, requested, session["session_id"])["thread_id"]


def _dataset_view(store: RunStore, row: Row) -> dict:
    view = {
        key: row[key] for key in (
            "dataset_id", "version", "sha256", "original_name", "byte_size", "media_type",
            "parser_profile_id", "sheet", "created_at_utc",
        )
    }
    view["header_row"] = int(row["header_row"] or 1)
    view["text_columns"] = json.loads(row["text_columns_json"] or "[]")
    view["published_at_column"] = row["published_at_column"]
    cached = store.get_cached_profile(
        row["sha256"], sheet=row["sheet"], parser_profile_id=row["parser_profile_id"],
        profile_version=profile_cache_version(view["header_row"], view["text_columns"]),
    )
    profile = None
    if cached is not None:
        profile = ProfileOut.model_validate_json(cached).model_dump(mode="json")
        profile["dataset_id"] = row["dataset_id"]
        for column in profile["columns"]:
            column["dataset_id"] = row["dataset_id"]
    return {**view, "cached_profile": profile}


def _datasets(store: RunStore, session_id: str) -> list[dict]:
    return [_dataset_view(store, row) for row in store.list_latest_datasets_for_session(session_id)]


def _runs(store: RunStore, session_id: str) -> list[dict]:
    return [run_summary(row) for row in store.list_runs_for_session(session_id) if row["thread_id"] is not None]


def _pending(store: RunStore, session_id: str, thread_id: str | None, *, source_run: str | None = None) -> dict | None:
    if thread_id is None:
        return None
    pending = store.get_pending_interrupt(thread_id, session_id=session_id)
    if pending is not None and pending["status"] in {"PENDING", "RESUMING"} and (
        source_run is None or pending["source_run_id"] == source_run
    ):
        return json.loads(pending["prompt_json"])
    return None


def _run_response(run_id: str, session_id: str, thread_id: str, **extra) -> dict:
    return {"run_id": run_id, "session_id": session_id, "thread_id": thread_id, "status": "RUNNING", **extra}


@router.get("/health")
def health(request: Request):
    runtime = request.app.state.runtime
    busy, active_run_id = runtime.slot_status() if runtime is not None else (False, None)
    rag_available = bool(runtime is not None and runtime.rag_retriever is not None)
    mcp_enabled = request.app.state.mcp_enabled
    return {
        "status": "ok", "ready": runtime.ready if runtime is not None else False,
        "image_id": runtime.image_id if runtime is not None else request.app.state.image_id,
        "slot_busy": busy, "active_run_id": active_run_id, "rag_available": rag_available, "rag_enabled_default": False,
        "mcp_endpoint": f"{str(request.base_url).rstrip('/')}/mcp" if mcp_enabled else None,
        "mcp_tools": ["profile_dataset", "run_dsl_metric", "list_financial_metrics"] if mcp_enabled else [],
        "llm": getattr(request.app.state, "llm_info", {"enabled": False, "mode": "offline_demo"}),
    }


@router.get("/rag/dictionary")
def rag_dictionary(runtime: Runtime):
    retriever = runtime.rag_retriever
    if retriever is None:
        return {"available": False, "manifest": None, "documents": []}
    return {
        "available": True,
        "manifest": retriever.manifest.__dict__,
        "documents": retriever.list_documents(),
    }


@router.get("/semantic/presets")
def list_semantic_presets():
    return {"presets": [pack.model_dump(mode="json") for pack in list_preset_packs()]}


@router.get("/preferences")
def get_preferences(runtime: Runtime):
    return {"preferences": runtime.get_workspace_preferences().model_dump(mode="json")}


@router.put("/preferences")
def update_preferences(body: WorkspacePreferencesInput, runtime: Runtime):
    saved = runtime.update_workspace_preferences(body)
    return {"preferences": saved.model_dump(mode="json")}


@router.post("/sessions", status_code=201)
def create_session(runtime: Runtime, body: NewSession | None = None):
    body = body or NewSession()
    return dict(runtime.store.create_or_get_session(body.session_id or f"sess_{uuid4().hex}", title=body.title))


@router.get("/sessions")
def list_sessions(runtime: Runtime):
    return {"sessions": [dict(row) for row in runtime.store.list_sessions()]}


@router.patch("/sessions/{session_id}")
def update_session(session_id: str, body: UpdateSession, session: OwnedSession, runtime: Runtime):
    if "title" not in body.model_fields_set:
        return dict(session)
    return dict(
        runtime.store.rename_session(
            session_id, body.title, expected_thread_id=session["thread_id"],
        )
    )


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str, session: OwnedSession, runtime: Runtime):
    for path, sha256 in runtime.delete_session(session_id):
        runtime.store.cleanup_unreferenced_snapshot(path, sha256=sha256)
    return {"deleted": True, "session_id": session_id}


@router.get("/sessions/{session_id}/state")
def session_state(session_id: str, session: OwnedSession, runtime: Runtime):
    store = runtime.store
    thread_id = session["thread_id"]
    return {
        "session": dict(session),
        "summary": runtime.get_session_summary(session_id, thread_id).model_dump(mode="json"),
        "datasets": _datasets(store, session_id), "pending_interrupt": _pending(store, session_id, thread_id),
        "runs": _runs(store, session_id),
        "metrics": [metric.model_dump(mode="json") for metric in runtime.list_session_metrics(session_id)],
    }


@router.get("/sessions/{session_id}/metrics")
def list_session_metrics(session_id: str, session: OwnedSession, runtime: Runtime):
    return {
        "metrics": [metric.model_dump(mode="json") for metric in runtime.list_session_metrics(session_id)],
        "presets": [pack.model_dump(mode="json") for pack in list_preset_packs()],
    }


@router.put("/sessions/{session_id}/metrics/{metric_id}")
def upsert_session_metric(
    session_id: str,
    metric_id: MetricIdStr,
    body: MetricDefinitionInput,
    session: OwnedSession,
    runtime: Runtime,
):
    saved = runtime.upsert_session_metric(session_id, metric_id, body)
    return {"metric": saved.model_dump(mode="json")}


@router.delete("/sessions/{session_id}/metrics/{metric_id}")
def delete_session_metric(
    session_id: str,
    metric_id: MetricIdStr,
    session: OwnedSession,
    runtime: Runtime,
):
    deleted = runtime.delete_session_metric(session_id, metric_id)
    if not deleted:
        raise APIError(404, "NOT_FOUND", "Session metric was not found")
    return {"deleted": True, "metric_id": metric_id}


@router.post("/sessions/{session_id}/metrics/presets/{pack_id}")
def apply_session_metric_preset(
    session_id: str,
    pack_id: MetricIdStr,
    session: OwnedSession,
    runtime: Runtime,
):
    applied = runtime.apply_metric_preset(session_id, pack_id)
    return {
        "pack_id": pack_id,
        "applied_count": len(applied),
        "metrics": [metric.model_dump(mode="json") for metric in runtime.list_session_metrics(session_id)],
    }


@router.get("/scenarios")
def list_scenarios():
    return {"scenarios": SCENARIOS}


@router.post("/sessions/{session_id}/scenarios/{scenario_id}/load")
def load_scenario(session_id: str, scenario_id: str, session: OwnedSession, runtime: Runtime, request: Request):
    scenario = SCENARIOS_BY_ID.get(scenario_id)
    if scenario is None:
        raise LookupError("Unknown scenario")
    store = runtime.store
    datasets = []
    for filename in scenario.dataset_files:
        record = ingest_dataset(
            DEMO_DATA_ROOT / filename, store, request.app.state.inputs_root,
            session_id=session_id, dataset_id=Path(filename).stem, require_session=True,
        )
        row = store.get_dataset_for_session(session_id, record.dataset_id, record.version)
        datasets.append(_dataset_view(store, row))
    return {"scenario": scenario, "datasets": datasets, "question": scenario.question}


@router.post(
    "/sessions/{session_id}/datasets", status_code=201,
    openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["file"], "properties": {
            "file": {"type": "string", "format": "binary"}, "dataset_id": {"type": "string"},
            "parser_profile_id": {"type": "string"}, "sheet": {"type": "string"},
        },
    }}}}},
)
async def upload_dataset(session_id: str, session: OwnedSession, runtime: Runtime, request: Request):
    store = runtime.store
    try:
        record = await receive_dataset(
            request, store=store, session_id=session_id, inputs_root=request.app.state.inputs_root,
            upload_root=request.app.state.upload_root,
        )
    except UploadTooLarge as exc:
        raise APIError(413, "INPUT_INVALID", str(exc)) from exc
    row = await to_thread.run_sync(store.get_dataset_for_session, session_id, record.dataset_id, record.version)
    return await to_thread.run_sync(_dataset_view, store, row)


@router.get("/sessions/{session_id}/datasets")
def list_datasets(session_id: str, session: OwnedSession, runtime: Runtime):
    return {"datasets": _datasets(runtime.store, session_id)}


@router.post("/sessions/{session_id}/datasets/{dataset_id}/profile")
def profile_dataset(session_id: str, dataset_id: str, session: OwnedSession, runtime: Runtime, request: Request):
    store = runtime.store
    row = store.get_dataset_for_session(session_id, dataset_id)
    lease = runtime.execution_slot.try_acquire(f"profile_{uuid4().hex}", "profile")
    cleanup_confirmed = True
    try:
        result = run_profile_dataset(
            runtime.executor, store, runtime.image_id, session_id=session_id, dataset_id=dataset_id,
            dataset_version=row["version"], inputs_root=request.app.state.inputs_root,
        )
        cleanup_confirmed = not result.container_triggered or result.cleanup_confirmed
        if not cleanup_confirmed:
            raise APIError(503, "INFRA_ERROR", "Sandbox cleanup could not be confirmed")
        return {"dataset": _dataset_view(store, row), "profile": result.profile.model_dump(mode="json")}
    except (SandboxRunnerError, SandboxInfraError) as exc:
        cleanup_confirmed = not exc.container_triggered or getattr(exc, "cleanup_confirmed", False)
        raise
    finally:
        runtime.finish_profile(lease, cleanup_confirmed=cleanup_confirmed)


@router.post("/sessions/{session_id}/datasets/{dataset_id}/preview")
def preview_dataset(
    session_id: str, dataset_id: str, session: OwnedSession, runtime: Runtime, request: Request,
    body: PreviewDatasetOptions | None = None,
):
    options = body or PreviewDatasetOptions()
    store = runtime.store
    row = store.get_dataset_for_session(session_id, dataset_id)
    lease = runtime.execution_slot.try_acquire(f"preview_{uuid4().hex}", "preview")
    cleanup_confirmed = True
    try:
        result = run_preview_dataset(
            runtime.executor, store, runtime.image_id, session_id=session_id, dataset_id=dataset_id,
            dataset_version=row["version"], parser_profile_id=options.parser_profile_id,
            sheet=options.sheet if "sheet" in options.model_fields_set else ...,
            max_rows=options.max_rows, inputs_root=request.app.state.inputs_root,
        )
        cleanup_confirmed = not result.container_triggered or result.cleanup_confirmed
        if not cleanup_confirmed:
            raise APIError(503, "INFRA_ERROR", "Sandbox cleanup could not be confirmed")
        return {"dataset_id": dataset_id, "version": row["version"], **result.preview}
    except (SandboxRunnerError, SandboxInfraError) as exc:
        cleanup_confirmed = not exc.container_triggered or getattr(exc, "cleanup_confirmed", False)
        raise
    finally:
        runtime.finish_profile(lease, cleanup_confirmed=cleanup_confirmed)


@router.patch("/sessions/{session_id}/datasets/{dataset_id}/options")
def update_dataset_options(
    session_id: str, dataset_id: str, body: UpdateDatasetOptions,
    session: OwnedSession, runtime: Runtime, request: Request,
):
    store = runtime.store
    with runtime.dataset_options_lock(session_id, dataset_id):
        candidate = prepare_dataset_options(
            store, session_id=session_id, dataset_id=dataset_id, parser_profile_id=body.parser_profile_id,
            sheet=body.sheet if "sheet" in body.model_fields_set else ...,
            header_row=body.header_row, text_columns=body.text_columns,
            published_at_column=(
                body.published_at_column if "published_at_column" in body.model_fields_set else ...
            ),
        )
        profile = None
        if body.auto_profile:
            lease = runtime.execution_slot.try_acquire(f"profile_{uuid4().hex}", "profile")
            cleanup_confirmed = True
            try:
                result = run_profile_dataset(
                    runtime.executor, store, runtime.image_id, session_id=session_id, dataset_id=dataset_id,
                    candidate=candidate, inputs_root=request.app.state.inputs_root,
                )
                cleanup_confirmed = not result.container_triggered or result.cleanup_confirmed
                if not cleanup_confirmed:
                    raise APIError(503, "INFRA_ERROR", "Sandbox cleanup could not be confirmed")
                profile = result.profile
            except (SandboxRunnerError, SandboxInfraError) as exc:
                cleanup_confirmed = not exc.container_triggered or getattr(exc, "cleanup_confirmed", False)
                raise
            finally:
                runtime.finish_profile(lease, cleanup_confirmed=cleanup_confirmed)
        record = register_dataset_options(store, session_id=session_id, candidate=candidate, profile=profile)
        row = store.get_dataset_for_session(session_id, dataset_id, record.version)
        return {"dataset": _dataset_view(store, row), "profile": profile.model_dump(mode="json") if profile else None}


@router.delete("/sessions/{session_id}/datasets/{dataset_id}")
def delete_dataset(session_id: str, dataset_id: str, session: OwnedSession, runtime: Runtime):
    for path, sha256 in runtime.delete_dataset_for_session(session_id, dataset_id):
        runtime.store.cleanup_unreferenced_snapshot(path, sha256=sha256)
    return {"deleted": True, "dataset_id": dataset_id}


@router.post("/runs", status_code=202)
def submit_run(body: NewRun, request: Request, runtime: Runtime):
    session_id = _caller(request)
    store = runtime.store
    thread_id = _thread_id(_session(store, session_id), body.thread_id, store)
    pointers = None
    if body.dataset_ids is not None:
        pointers = []
        for dataset_id in unique_ids(body.dataset_ids):
            row = store.get_dataset_for_session(session_id, dataset_id)
            pointers.append(DatasetPointer(
                dataset_id=dataset_id, version=row["version"], sha256=row["sha256"],
                parser_profile_id=row["parser_profile_id"], sheet=row["sheet"],
                header_row=row["header_row"], text_columns=json.loads(row["text_columns_json"]),
                published_at_column=row["published_at_column"],
            ))
    if body.rag_enabled and runtime.rag_retriever is None and not is_guidance_question(body.question):
        raise APIError(503, "INFRA_ERROR", "Offline dictionary RAG is not loaded")
    handle = runtime.submit_run(
        session_id, thread_id, question=body.question, dataset_records=pointers,
        authorize_python=body.authorize_python, rag_enabled=body.rag_enabled,
    )
    if handle.guidance is not None:
        return _run_response(handle.run_id, session_id, thread_id, status="SUCCEEDED",
                             outcome_kind="guidance", guidance=handle.guidance)
    return _run_response(handle.run_id, session_id, thread_id)


@router.post("/runs/row-followup", status_code=202)
def row_followup(body: NewRowFollowup, request: Request, runtime: Runtime):
    key = _parse_row_key_json(body.row_key_json) if body.row_key_json is not None else body.row_key
    if key is None:
        raise ValueError("Either row_key or row_key_json is required")
    followup = RowFollowupRequest.model_validate({
        **body.model_dump(exclude={"thread_id", "row_key_json"}), "row_key": key,
    })
    session_id = _caller(request)
    store = runtime.store
    store.get_run_for_session(body.run_id, session_id)
    thread_id = _thread_id(_session(store, session_id), body.thread_id, store)
    handle = runtime.submit_row_followup(session_id, thread_id, followup)
    return _run_response(handle.run_id, session_id, thread_id, route="row_followup")


class _EventStream(StreamingResponse):
    """Stop the synchronous subscription promptly on ASGI disconnect."""

    def __init__(self, events, stop: Event):
        self.stop = stop
        self.events = events
        super().__init__(
            self.frames(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def frames(self):
        while (event := await to_thread.run_sync(next, self.events, None, abandon_on_cancel=True)) is not None:
            data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
            yield f"id: {event['event_seq']}\nevent: {event['event_type']}\ndata: {data}\n\n"

    async def __call__(self, scope, receive, send):
        try:
            async with create_task_group() as tasks:
                async def disconnect():
                    await self.listen_for_disconnect(receive)
                    self.stop.set()
                    tasks.cancel_scope.cancel()

                tasks.start_soon(disconnect)
                try:
                    await self.stream_response(send)
                except OSError:
                    pass
                finally:
                    self.stop.set()
                    tasks.cancel_scope.cancel()
        finally:
            await self.body_iterator.aclose()


@router.get("/runs/{run_id}/events", response_class=StreamingResponse)
def events(run_id: str, request: Request, runtime: Runtime, after_seq: Annotated[int, Query(ge=0)] = 0):
    session_id = _caller(request, query_fallback=True)
    runtime.store.get_run_for_session(run_id, session_id)
    last_id = request.headers.get("Last-Event-ID")
    if last_id:
        after_seq = max(after_seq, int(last_id))
    if after_seq >= 2**63:
        raise ValueError("Event sequence is out of range")
    stop = Event()
    return _EventStream(runtime.subscribe_events(run_id, session_id=session_id, after_seq=after_seq, stop=stop), stop)


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str, request: Request, runtime: Runtime):
    return {"run_id": run_id, "cancel_requested": runtime.cancel_run(run_id, session_id=_caller(request))}


@router.post("/threads/{thread_id}/resume", status_code=202)
def resume(thread_id: str, body: Resume, request: Request, runtime: Runtime):
    session_id = _caller(request)
    _owned_thread(runtime.store, thread_id, session_id)
    response = ClarificationResponse(selected_option=body.selected_option, clarifications=body.clarifications)
    handle = runtime.resume_clarification(
        thread_id, session_id=session_id, interrupt_id=body.interrupt_id, response=response,
        rag_enabled=body.rag_enabled, authorize_python=body.authorize_python,
    )
    return _run_response(handle.run_id, session_id, thread_id, interrupt_id=body.interrupt_id)


@router.post("/threads/{thread_id}/cancel-clarification")
def cancel_clarification(thread_id: str, request: Request, runtime: Runtime, body: CancelClarification | None = None):
    session_id = _caller(request)
    _owned_thread(runtime.store, thread_id, session_id)
    runtime.cancel_clarification(thread_id, session_id=session_id, interrupt_id=body.interrupt_id if body else None)
    return {"thread_id": thread_id, "status": "CANCELLED"}


@router.get("/runs")
def list_runs(request: Request, runtime: Runtime):
    session_id = _caller(request)
    _session(runtime.store, session_id)
    return {"runs": _runs(runtime.store, session_id)}


@router.get("/runs/{run_id}")
def detail(run_id: str, request: Request, runtime: Runtime):
    session_id = _caller(request)
    run = runtime.store.get_run_for_session(run_id, session_id)
    return run_detail(runtime.store, run, _pending(runtime.store, session_id, run["thread_id"], source_run=run_id))


@router.get("/runs/{run_id}/table")
def table(
    run_id: str, request: Request, runtime: Runtime, artifact_id: str | None = None,
    page: Annotated[int, Query(ge=1)] = 1, page_size: Annotated[int, Query(ge=1, le=200)] = 50,
):
    run = runtime.store.get_run_for_session(run_id, _caller(request))
    return Publication(runtime.store, run).table(artifact_id, page, page_size)


@router.get("/runs/{run_id}/table.csv", response_class=StreamingResponse)
def table_csv(
    run_id: str, request: Request, runtime: Runtime, artifact_id: str | None = None,
):
    session_id = _caller(request, query_fallback=True)
    run = runtime.store.get_run_for_session(run_id, session_id)
    resolved_id, content, meta = Publication(runtime.store, run).table_csv_info(artifact_id)
    safe_id = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in resolved_id)
    filename = f"datapilot_{run_id[:10]}_{safe_id}.csv"
    return StreamingResponse(
        iter((content,)),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-DataPilot-Total-Rows": str(meta["total_rows"]),
            "X-DataPilot-Published-Rows": str(meta["published_rows"]),
            "X-DataPilot-Truncated": "true" if meta["truncated"] else "false",
            "Access-Control-Expose-Headers": (
                "X-DataPilot-Total-Rows, X-DataPilot-Published-Rows, X-DataPilot-Truncated"
            ),
        },
    )


@router.get("/runs/{run_id}/brief", response_class=StreamingResponse)
def export_run_brief(
    run_id: str,
    request: Request,
    runtime: Runtime,
    format: BriefFormat = "markdown",
):
    session_id = _caller(request, query_fallback=True)
    run = runtime.store.get_run_for_session(run_id, session_id)
    filename, media_type, content = render_run_brief(runtime.store, run, fmt=format)
    return StreamingResponse(
        iter((content.encode("utf-8"),)),
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


@router.get("/runs/{run_id}/row-evidence")
def row_evidence(
    run_id: str, request: Request, runtime: Runtime, artifact_id: str, row_key: str | None = None,
    column_id: str | None = None, row_key_json: str | None = None,
):
    session_id = _caller(request)
    runtime.store.get_run_for_session(run_id, session_id)
    if row_key_json is not None:
        key = _parse_row_key_json(row_key_json)
    elif row_key is not None:
        key = row_key
        if row_key.lstrip().startswith("["):
            try:
                key = json.loads(row_key)
            except json.JSONDecodeError:
                pass
    else:
        raise ValueError("Either row_key or row_key_json is required")
    result = inspect_published_row_evidence(
        runtime.store, session_id=session_id,
        request=RowFollowupRequest(run_id=run_id, artifact_id=artifact_id, row_key=key, column_id=column_id),
    )
    return result.model_dump(mode="json")


@router.get("/runs/{run_id}/artifacts/{artifact_name}", response_class=StreamingResponse)
def artifact(run_id: str, artifact_name: str, request: Request, runtime: Runtime):
    session_id = _caller(request, query_fallback=True)
    store = runtime.store
    run = store.get_run_for_session(run_id, session_id)
    record = store.get_artifact_for_session(run_id, artifact_name, session_id)
    if record is None:
        raise LookupError("Artifact is not registered")
    content = artifact_bytes(run, record)
    return StreamingResponse(iter((content,)), media_type=ARTIFACT_MEDIA_TYPES[artifact_name])


def _trace_records(run: Row, root: Path) -> list[dict]:
    if not run["trace_path"]:
        return []
    path = Path(run["trace_path"]).resolve()
    if path.parent != root.resolve() or path.suffix != ".jsonl" or not path.is_file():
        return []
    records = []
    with path.open("rb") as stream:
        for raw_line in stream:
            try:
                record = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(record, dict) and record.get("run_id") == run["run_id"]:
                records.append(record)
    return records


@router.get("/observability/summary")
def observability_summary(
    request: Request,
    runtime: Runtime,
    scope: str = Query("session", pattern="^(session|workspace)$"),
    days: int = Query(7, ge=0, le=365),
    recent_limit: int = Query(20, ge=1, le=50),
):
    target_session = _caller(request) if scope == "session" else None
    return build_observability_summary(
        runtime.store,
        session_id=target_session,
        days=days,
        recent_limit=recent_limit,
        logs_root=runtime.logs_root,
    )


@router.get("/runs/{run_id}/trace")
def trace(run_id: str, request: Request, runtime: Runtime):
    session_id = _caller(request)
    run = runtime.store.get_run_for_session(run_id, session_id)
    records = _trace_records(run, runtime.logs_root)
    return {
        "run_id": run_id,
        "events": runtime.store.list_run_events(run_id, session_id=session_id),
        "trace_records": records,
        "metrics_summary": summarize_run_telemetry(
            runtime.store,
            run_id,
            run=dict(run),
            trace_records=records,
            logs_root=runtime.logs_root,
        ),
    }


@router.post("/runs/{run_id}/replay", status_code=202)
def replay(run_id: str, request: Request, runtime: Runtime):
    session_id = _caller(request)
    run = runtime.store.get_run_for_session(run_id, session_id)
    publication = Publication(runtime.store, run)
    manifest = publication.manifest()
    metadata = publication.replay(manifest)
    frozen_plan = replay_plan(metadata)
    handle = runtime.submit_run(
        session_id, run["thread_id"], question=run["question"], dataset_records=replay_datasets(metadata, manifest),
        parent_run_id=run_id, authorize_python=frozen_plan.route == "python", replay_plan=frozen_plan,
    )
    return {"run_id": handle.run_id, "parent_run_id": run_id, "status": "RUNNING"}
