"""HTTP contract tests with real graph and verification, using a local sandbox double."""

import asyncio
import csv
import json
import runpy
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
from pathlib import Path
from threading import Barrier, Event
from time import monotonic
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_app.api.app import create_app
from agent_app.interactive.guidance import is_guidance_question
from agent_app.llm import LlmSettings, OpenAICompatibleClient
from agent_app.sandbox.collector import collect_outputs
from agent_app.sandbox.executor import RunResult
from agent_app.schemas import BoundaryPair, Candidate, OutputSpec, ResultField, TerminalDecision
from agent_app.schemas.plan import TableOverview
from agent_app.storage.db import RunStore


REPO = Path(__file__).resolve().parents[2]
IMAGE = "sha256:" + "a" * 64
RETAIL = (
    "order_id,ingest_seq,order_date,category,region,amount_cny,is_refunded\n"
    "RAW_ROW_314159,1,2025-10-03,数码,东,30,0\n"
    "order_2,2,2025-11-04,食品,西,40,0\n"
    "order_3,3,2025-10-05,数码,东,10,1\n"
).encode()
UPDATED_RETAIL = RETAIL.replace(b",30,0", b",35,0")
SCENARIO_IDS = {
    "orders_category_summary", "orders_refund_chart", "orders_dedup_region", "nav_financial_asof",
    "nav_return_drawdown", "corp_roe", "nav_benchmark_corr", "clarify_best_asset", "python_audited_demo",
}


class LocalExecutor:
    """Execute trusted test tickets through the production entrypoint without Docker."""

    def __init__(self, store, root, entry):
        self.store = store
        self.staging_root = root / "staging"
        self.entry = entry
        self.tickets = []
        self.startups = 0
        self.block_dsl = False
        self.entered = Event()
        self.release = Event()
        self.cancel_seen = Event()

    def startup_cleanup(self, *, image_id):
        assert image_id == IMAGE
        self.startups += 1

    def run_container(
        self, ticket, *, image_id, inputs, session_id, dataset_id=None, dataset_version=None,
        attempt=1, finalize_on_success=True, run_id=None, cancel=None, **kwargs,
    ):
        assert image_id == IMAGE
        mode = ticket["mode"]
        run_id = run_id or f"run_{uuid4().hex}"
        self.tickets.append((mode, run_id, ticket))
        staging = self.staging_root / run_id / str(attempt)
        in_dir, job_dir, out_dir = (staging / name for name in ("in", "job", "out"))
        for directory in (in_dir, job_dir, out_dir):
            directory.mkdir(parents=True)
        for name, payload in inputs.items():
            (in_dir / name).write_bytes(payload)
        (job_dir / "ticket.json").write_text(json.dumps(ticket), encoding="utf-8")

        self.store.start_run_attempt(
            run_id, session_id=session_id, dataset_id=dataset_id, dataset_version=dataset_version,
            attempt=attempt, staging_dir=staging,
        )
        result = RunResult(
            run_id=run_id, image_digest=image_id, staging_dir=staging, container_id=uuid4().hex,
            exit_code=0, container_triggered=True, cleanup_confirmed=True,
        )
        self.store.attach_container(run_id, result.container_id, staging)

        if mode == "dsl_run" and self.block_dsl:
            self.entered.set()
            deadline = monotonic() + 15
            while not self.release.wait(0.02):
                assert monotonic() < deadline, "The test did not release the sandbox"
                if cancel.is_set():
                    self.cancel_seen.set()
                    assert self.release.wait(15), "The test did not release sandbox cleanup"
                    break
        if cancel is not None and cancel.is_set():
            result.error_code = "CANCELLED"
            result.exit_code = 1
            self.store.finish_run(run_id, "CANCELLED", result.error_code)
            return result

        stderr = StringIO()
        self.entry.__globals__.update(IN_DIR=in_dir, JOB_DIR=job_dir, OUT_DIR=out_dir)
        csv_limit = csv.field_size_limit()
        try:
            with redirect_stderr(stderr):
                self.entry()
        except SystemExit as exc:
            result.exit_code = exc.code
            result.error_code = "EXEC_ERROR"
        finally:
            csv.field_size_limit(csv_limit)
        result.stderr = stderr.getvalue().encode()
        if result.error_code:
            self.store.finish_run(run_id, "FAILED", result.error_code)
        else:
            result.outputs = collect_outputs(out_dir, staging, preview=mode == "preview")
            if finalize_on_success:
                self.store.finish_run(run_id, "SUCCEEDED")
        return result


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)
    store = RunStore(tmp_path / "runs.sqlite")
    executor = LocalExecutor(store, tmp_path, entry)

    def app_factory():
        return create_app(store=store, executor=executor, data_root=tmp_path, image_id=IMAGE,
                          llm_settings=LlmSettings())

    return app_factory, store, executor


@pytest.fixture
def api(setup):
    app_factory, store, executor = setup
    app = app_factory()
    with TestClient(app) as client:
        try:
            yield client, app, store, executor
        finally:
            executor.release.set()


def _ok(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def _error(response, status, code):
    assert response.status_code == status, response.text
    payload = response.json()
    assert set(payload) == {"code", "message"}
    assert payload["code"] == code
    assert payload["message"]


def _session(client, session_id="session_api", **kwargs):
    session = _ok(client.post("/api/sessions", json={"session_id": session_id, **kwargs}), 201)
    return session, {"X-Session-Id": session["session_id"]}


def _upload(
    client, headers, data=RETAIL, *, dataset_id="retail_orders", filename="retail_orders.csv", **options,
):
    session_id = headers["X-Session-Id"]
    return client.post(
        f"/api/sessions/{session_id}/datasets", headers=headers,
        files={"file": (filename, data)}, data={"dataset_id": dataset_id, **options},
    )


def _scenario(client, headers, scenario_id):
    session_id = headers["X-Session-Id"]
    return _ok(client.post(f"/api/sessions/{session_id}/scenarios/{scenario_id}/load", headers=headers))


def _scenario_question(client, scenario_id):
    scenarios = _ok(client.get("/api/scenarios"))["scenarios"]
    return next(scenario["question"] for scenario in scenarios if scenario["id"] == scenario_id)


def _submit(client, headers, question, dataset_ids=None, **options):
    payload = {"question": question, **options}
    if dataset_ids is not None:
        payload["dataset_ids"] = dataset_ids
    return client.post("/api/runs", json=payload, headers=headers)


def _events(client, run_id, headers=None, **params):
    response = client.get(f"/api/runs/{run_id}/events", headers=headers, params=params)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    events = []
    for frame in response.text.strip().split("\n\n") if response.text.strip() else ():
        seq, event_type, data = frame.splitlines()
        event = json.loads(data.removeprefix("data: "))
        assert seq == f'id: {event["event_seq"]}'
        assert event_type == f'event: {event["event_type"]}'
        assert event["run_id"] == run_id
        events.append(event)
    return events


def _retail_run(client, headers):
    dataset = _ok(_upload(client, headers), 201)
    question = _scenario_question(client, "orders_category_summary")
    handle = _ok(_submit(client, headers, question, [dataset["dataset_id"]]), 202)
    return handle["run_id"]


def _paused_run(client, headers):
    scenario = _scenario(client, headers, "clarify_best_asset")
    handle = _ok(_submit(client, headers, scenario["question"], [d["dataset_id"] for d in scenario["datasets"]]), 202)
    events = _events(client, handle["run_id"], headers)
    assert events[-1]["event_type"] == "terminal"
    assert events[-1]["status"] == "PAUSED", events[-1]
    prompt = next(e["payload"] for e in events if e["event_type"] == "clarification")
    return handle, prompt


@pytest.mark.parametrize("question", ["你好！", "👋 您好。", "在吗？", "HI", "Hello 👋", "帮助", "怎么用？", "你能做什么？"])
def test_guidance_matches_whole_phrases(question):
    assert is_guidance_question(question)
    assert not is_guidance_question(f"{question}，帮我按品类汇总销售额")


@pytest.mark.parametrize("enabled", [False, True])
def test_guidance_uses_only_cached_profile_for_selected_version(setup, monkeypatch, enabled):
    _, store, executor = setup
    provider_calls = []

    def reject_provider_call(request):
        provider_calls.append(request)
        pytest.fail("Guidance must not send a provider request")

    monkeypatch.setattr(
        "agent_app.api.app.OpenAICompatibleClient",
        lambda settings: OpenAICompatibleClient(settings, transport=httpx.MockTransport(reject_provider_call)),
    )
    app = create_app(
        store=store, executor=executor, data_root=executor.staging_root.parent, image_id=IMAGE,
        enable_mcp=False, enable_rag=False, llm_settings=LlmSettings(enabled=enabled, api_key="fixture-key"),
    )

    def guide(client, headers, question, datasets):
        ticket_count = len(executor.tickets)
        result = _ok(_submit(client, headers, question, datasets, rag_enabled=True, authorize_python=True), 202)
        assert result["status"] == "SUCCEEDED" and result["outcome_kind"] == "guidance"
        run_id = result["run_id"]
        event, = _events(client, run_id, headers)
        assert event["event_type"] == "terminal"
        assert event["payload"]["model_call_count"] == 0
        assert event["payload"]["container_triggered"] is False
        assert len(executor.tickets) == ticket_count
        assert store.get_run_model_usage(run_id)["call_count"] == 0
        detail = _ok(client.get(f"/api/runs/{run_id}", headers=headers))
        assert detail["manifest"] is None and detail["verification_level"] is None
        assert detail["answer"] is None and detail["guidance"] == result["guidance"]
        return result["guidance"]

    with TestClient(app) as client:
        _, headers = _session(client)
        no_dataset_reply = guide(client, headers, "你好！", [])
        assert "上传表格" in no_dataset_reply and "内置示例" in no_dataset_reply
        assert guide(client, headers, "怎么用？", None) == no_dataset_reply
        _error(_submit(client, headers, "汇总销售额", []), 400, "INPUT_INVALID")
        selected = ["sales"]
        first = _ok(_upload(client, headers, "品类,销售额\n食品,40\n".encode(),
                            dataset_id="sales", filename="sales.csv"), 201)
        no_cache_reply = guide(client, headers, "Hello 👋", selected)
        assert "sales.csv" in no_cache_reply and all(value not in no_cache_reply for value in ("1 行", "品类", "销售额"))
        _, other_headers = _session(client, "other_session")
        _error(_submit(client, other_headers, "Hello 👋", selected), 403, "POLICY_DENIED")
        profile_endpoint = f"/api/sessions/{headers['X-Session-Id']}/datasets/sales/profile"
        _ok(client.post(profile_endpoint, headers=headers))
        cached_reply = guide(client, headers, "你能做什么？", selected)
        assert all(value in cached_reply for value in ("sales.csv", "1 行", "品类", "销售额"))
        second = _ok(_upload(client, headers, "区域,收入\n东,20\n西,30\n".encode(),
                             dataset_id="sales", filename="sales.csv"), 201)
        assert second["version"] == first["version"] + 1
        assert guide(client, headers, "Hello 👋", selected) == no_cache_reply
        _ok(client.post(profile_endpoint, headers=headers))
        new_reply = guide(client, headers, "你能做什么？", selected)
        assert all(value in new_reply for value in ("2 行", "区域", "收入"))
        assert all(value not in new_reply for value in ("品类", "销售额"))
        runs = _ok(client.get(f"/api/sessions/{headers['X-Session-Id']}/state", headers=headers))["runs"]
        assert {run["guidance"] for run in runs} >= {cached_reply, new_reply}
    assert provider_calls == []


def test_dataset_deletion_keeps_overview_and_other_runs_readable(api, monkeypatch):
    client, app, store, _ = api
    session, headers = _session(client)
    session_id = session["session_id"]
    session_url = f"/api/sessions/{session_id}"
    dataset = _ok(_upload(client, headers, b"amount\n40\n", dataset_id="overview_data"), 201)
    dataset_id = dataset["dataset_id"]

    def propose_overview(plan_in, **kwargs):
        return TableOverview(
            route="table_overview", dataset_id=dataset_id, column_ids=[plan_in.available_columns[0].id],
        )

    with monkeypatch.context() as patch:
        patch.setattr(app.state.runtime.planner, "propose_plan", propose_overview)
        overview_id = _ok(_submit(client, headers, "查看这张表的结构", [dataset_id]), 202)["run_id"]
        terminal = _events(client, overview_id, headers)[-1]
        assert terminal["status"] == "SUCCEEDED" and terminal["payload"]["outcome_kind"] == "guidance"

    overview_url = f"/api/runs/{overview_id}"
    assert store.get_run_for_session(overview_id, session_id)["dataset_id"] == dataset_id
    assert _ok(client.get(overview_url, headers=headers))["guidance"]

    other_id = _retail_run(client, headers)
    assert _events(client, other_id, headers)[-1]["status"] == "SUCCEEDED"
    other_url = f"/api/runs/{other_id}"
    other_detail = _ok(client.get(other_url, headers=headers))
    assert other_detail["answer"]["status"] == "completed"

    assert _ok(client.delete(f"{session_url}/datasets/{dataset_id}", headers=headers)) == {
        "deleted": True, "dataset_id": dataset_id,
    }
    state = _ok(client.get(f"{session_url}/state", headers=headers))
    assert [dataset["dataset_id"] for dataset in state["datasets"]] == ["retail_orders"]
    assert _ok(client.get("/api/runs", headers=headers))["runs"] == state["runs"]
    runs = {run["run_id"]: run for run in state["runs"]}
    assert set(runs) == {overview_id, other_id}
    assert runs[overview_id]["status"] == "SUCCEEDED"
    assert runs[overview_id]["outcome_kind"] == "guidance"
    assert runs[overview_id]["guidance"] is None
    overview = _ok(client.get(overview_url, headers=headers))
    assert overview["guidance"] is None and overview["answer"] is None
    assert _ok(client.get(other_url, headers=headers)) == other_detail


def test_greeting_with_analysis_reaches_plan(api):
    client, _, _, _ = api
    _, headers = _session(client)
    dataset = _ok(_upload(client, headers), 201)
    result = _ok(_submit(client, headers, "你好，帮我按品类汇总销售额", [dataset["dataset_id"]]), 202)
    assert result["status"] == "RUNNING"
    assert any(event["state"] == "PLAN" and event["event_type"] == "enter"
               for event in _events(client, result["run_id"], headers))


def test_health_sessions_and_cors(api):
    client, _, _, _ = api
    assert _ok(client.get("/api/health")) == {
        "status": "ok", "ready": True, "image_id": IMAGE, "slot_busy": False, "active_run_id": None,
        "rag_available": True, "rag_enabled_default": False,
        "mcp_endpoint": "http://testserver/mcp",
        "mcp_tools": ["profile_dataset", "run_dsl_metric", "list_financial_metrics"],
        "llm": LlmSettings().to_public_dict(),
    }
    session, headers = _session(client, title="Q4 订单分析")
    automatic = _ok(client.post("/api/sessions"), 201)
    assert automatic["session_id"].startswith("sess_")
    assert automatic["thread_id"]
    assert set(session) == {"session_id", "thread_id", "title", "created_at_utc", "updated_at_utc"}
    assert session["title"] == "Q4 订单分析"
    assert [s["session_id"] for s in _ok(client.get("/api/sessions"))["sessions"]] == [
        session["session_id"], automatic["session_id"],
    ]
    state = _ok(client.get(f'/api/sessions/{session["session_id"]}/state', headers=headers))
    assert state["session"] == session
    assert state["summary"]["thread_id"] == session["thread_id"]
    assert state["summary"]["active_datasets"] == state["datasets"] == state["runs"] == []
    assert state["pending_interrupt"] is None
    for origin in ("http://127.0.0.1:5173", "http://localhost:5173"):
        preflight = client.options("/api/runs", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-session-id, content-type, last-event-id",
        })
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == origin


def test_dataset_upload_profile_cache_and_shared_snapshot_cleanup(api):
    client, app, store, executor = api
    session, headers = _session(client)
    other, other_headers = _session(client, "session_other")
    path = f'/api/sessions/{session["session_id"]}/datasets'
    view = _ok(_upload(client, headers), 201)
    assert view == {
        "dataset_id": "retail_orders", "version": 1, "sha256": sha256(RETAIL).hexdigest(),
        "original_name": "retail_orders.csv", "byte_size": len(RETAIL), "media_type": "text/csv",
        "parser_profile_id": "csv_utf8_v1", "sheet": None, "created_at_utc": view["created_at_utc"],
        "header_row": 1, "text_columns": [], "published_at_column": None, "cached_profile": None,
    }
    assert _ok(client.get(path, headers=headers)) == {"datasets": [view]}
    _error(_upload(client, headers, filename="orders.txt"), 400, "INPUT_INVALID")
    _error(_upload(client, headers, filename="orders.xlsx"), 400, "INPUT_INVALID")
    assert not executor.tickets
    lease = app.state.runtime.execution_slot.try_acquire("test_lease", "test")
    try:
        _error(client.post(f"{path}/retail_orders/profile", headers=headers), 409, "EXECUTION_SLOT_BUSY")
        assert _ok(client.get("/api/health"))["slot_busy"] is True
    finally:
        lease.release()

    profile = _ok(client.post(f"{path}/retail_orders/profile", headers=headers))
    assert profile["profile"]["dataset_id"] == "retail_orders"
    assert profile["dataset"]["dataset_id"] == "retail_orders"
    assert profile["profile"] == _ok(client.post(f"{path}/retail_orders/profile", headers=headers))["profile"]
    assert [mode for mode, _, _ in executor.tickets] == ["profile"]
    assert _ok(client.get(path, headers=headers))["datasets"][0]["cached_profile"] == profile["profile"]

    snapshot = Path(store.get_dataset(session["session_id"], "retail_orders")["stored_path"])
    other_path = f'/api/sessions/{other["session_id"]}/datasets'
    _ok(_upload(client, other_headers), 201)
    updated = _ok(_upload(client, headers, UPDATED_RETAIL), 201)
    assert updated["version"] == 2
    updated_snapshot = Path(store.get_dataset(session["session_id"], "retail_orders")["stored_path"])
    assert _ok(client.delete(f"{path}/retail_orders", headers=headers)) == {
        "deleted": True, "dataset_id": "retail_orders",
    }
    assert snapshot.is_file()
    assert not updated_snapshot.exists()
    assert _ok(client.get(path, headers=headers)) == {"datasets": []}
    _ok(client.delete(f"{other_path}/retail_orders", headers=other_headers))
    assert not snapshot.exists()


def test_upload_rejects_oversize_stream_before_reading_remainder(api):
    client, app, _, _ = api
    session, headers = _session(client)
    path = f'/api/sessions/{session["session_id"]}/datasets'
    exhausted_body = False

    async def content():
        nonlocal exhausted_body
        yield (b"--streamed\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.csv\""
               b"\r\nContent-Type: text/csv\r\n\r\n")
        chunk = b"column\n" + b"x" * (1024 * 1024 - 7)
        for _ in range(65):
            yield chunk
        exhausted_body = True
        yield b"\r\n--streamed--\r\n"

    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as async_client:
            return await async_client.post(
                path, content=content(), headers={**headers, "Content-Type": "multipart/form-data; boundary=streamed"},
            )

    _error(asyncio.run(request()), 413, "INPUT_INVALID")
    assert not exhausted_body
    assert _ok(client.get(path, headers=headers)) == {"datasets": []}


def test_upload_rejects_overlong_filename(api):
    client, app, _, executor = api
    _, headers = _session(client)
    response = _upload(client, headers, filename="a" * 256 + ".csv")
    _error(response, 400, "INPUT_INVALID")
    assert response.json()["message"] == "File name is too long"
    assert not executor.tickets
    assert not list(app.state.upload_root.iterdir())


@pytest.mark.parametrize("source", ["upload", "scenario"])
def test_dataset_intake_rejects_concurrently_deleted_session(api, monkeypatch, source):
    client, app, store, _ = api
    session, headers = _session(client)
    session_id = session["session_id"]
    session_path = f"/api/sessions/{session_id}"
    registering = Event()
    proceed = Event()
    snapshot_prepared = Event()
    register_dataset = store.register_dataset

    def delayed_registration(*args, prepare_snapshot, **kwargs):
        def track_snapshot():
            snapshot_prepared.set()
            prepare_snapshot()

        registering.set()
        assert proceed.wait(timeout=5)
        return register_dataset(*args, prepare_snapshot=track_snapshot, **kwargs)

    monkeypatch.setattr(store, "register_dataset", delayed_registration)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if source == "upload":
            pending = pool.submit(_upload, client, headers)
        else:
            pending = pool.submit(client.post, f"{session_path}/scenarios/nav_financial_asof/load", headers=headers)
        try:
            assert registering.wait(timeout=5)
            _ok(client.delete(session_path, headers=headers))
        finally:
            proceed.set()
        response = pending.result(timeout=5)

    _error(response, 404, "NOT_FOUND")
    assert response.json()["message"] == "Session was not found"
    assert not snapshot_prepared.is_set()
    assert store.list_latest_datasets_for_session(session_id) == []
    assert list(app.state.inputs_root.iterdir()) == []


def test_scenario_catalog_and_multidataset_load(api):
    client, _, _, _ = api
    session, headers = _session(client)
    scenarios = _ok(client.get("/api/scenarios"))["scenarios"]
    assert {s["id"] for s in scenarios} == SCENARIO_IDS
    assert len(scenarios) == len(SCENARIO_IDS)
    by_id = {s["id"]: s for s in scenarios}
    assert by_id["clarify_best_asset"]["is_clarification_demo"] is True
    assert by_id["python_audited_demo"]["requires_python_approval"] is True
    scenario = _scenario(client, headers, "nav_financial_asof")
    assert scenario["scenario"] == by_id["nav_financial_asof"]
    assert scenario["question"] == scenario["scenario"]["question"]
    assert {d["original_name"] for d in scenario["datasets"]} == {"nav_daily.csv", "corp_financials.csv"}
    datasets_path = f'/api/sessions/{session["session_id"]}/datasets'
    assert {d["dataset_id"] for d in _ok(client.get(datasets_path, headers=headers))["datasets"]} == {
        d["dataset_id"] for d in scenario["datasets"]
    }
    for dataset in scenario["datasets"]:
        assert dataset["sha256"] == sha256((REPO / "benchmark" / "data" / dataset["original_name"]).read_bytes()).hexdigest()
    _error(client.post(f'/api/sessions/{session["session_id"]}/scenarios/missing/load', headers=headers), 404, "NOT_FOUND")


def test_excel_upload_only_checks_signature_before_sandbox_profile(api):
    client, _, _, executor = api
    session, headers = _session(client)
    # A ZIP signature alone qualifies for intake. Decoding is deferred to PROFILE.
    excel = _ok(_upload(
        client, headers, b"PK\x03\x04not-a-workbook", dataset_id="book", filename="book.xlsx", sheet="Sales",
    ), 201)
    assert excel["parser_profile_id"] == "xlsx_ooxml_v1"
    assert excel["sheet"] == "Sales"
    assert excel["cached_profile"] is None
    assert not executor.tickets
    _error(client.post(
        f'/api/sessions/{session["session_id"]}/datasets/book/profile', headers=headers,
    ), 400, "INPUT_INVALID")
    (mode, _, ticket), = executor.tickets
    assert (mode, ticket["input_name"], ticket["sheet"]) == ("profile", "dataset.xlsx", "Sales")


def test_live_and_replayed_events_table_and_row_followup(api, monkeypatch):
    client, app, store, executor = api
    session, headers = _session(client)
    executor.block_dsl = True
    run_id = _retail_run(client, headers)
    assert executor.entered.wait(15)
    seeded = store.list_run_events(run_id, session_id=session["session_id"])
    assert seeded[0]["event_seq"] == 1
    assert seeded[-1]["event_type"] != "terminal"
    health = _ok(client.get("/api/health"))
    assert health["slot_busy"] is True
    assert health["active_run_id"] == run_id
    subscribed = Event()
    subscribe_events = app.state.runtime.subscribe_events

    def signal_subscription(*args, **kwargs):
        for event in subscribe_events(*args, **kwargs):
            subscribed.set()
            yield event

    monkeypatch.setattr(app.state.runtime, "subscribe_events", signal_subscription)
    with ThreadPoolExecutor() as pool:
        live = pool.submit(_events, client, run_id, session_id=session["session_id"])
        try:
            assert subscribed.wait(15)
        finally:
            executor.release.set()
        events = live.result(15)
    assert events[:len(seeded)] == seeded
    assert [event["event_seq"] for event in events] == list(range(1, len(events) + 1))
    assert events[-1]["event_type"] == "terminal"
    assert events[-1]["status"] == "SUCCEEDED", events[-1]
    assert _events(client, run_id, {**headers, "Last-Event-ID": "2"}, after_seq=1) == events[2:]
    assert _events(client, run_id, {**headers, "Last-Event-ID": "1"}, after_seq=2) == events[2:]

    url = f"/api/runs/{run_id}"
    detail = _ok(client.get(url, headers=headers))
    assert detail["verification_level"] == "verified_dsl"
    assert detail["route"] == "dsl"
    assert detail["answer"]["status"] == "completed"
    assert detail["row_evidence"] is None
    assert detail["stale_inputs"] is False
    assert detail["manifest"]["run_id"] == run_id
    assert detail["basis_card"] == detail["manifest"]["basis_card"]
    assert "RAW_ROW_314159" not in json.dumps(detail, ensure_ascii=False)
    trace = _ok(client.get(f"{url}/trace", headers=headers))
    assert trace["events"] == events
    assert trace["trace_records"]
    assert "RAW_ROW_314159" not in json.dumps(trace)
    first = _ok(client.get(f"{url}/table", headers=headers, params={"page_size": 1}))
    second = _ok(client.get(f"{url}/table", headers=headers, params={"page": 2, "page_size": 1}))
    third = _ok(client.get(f"{url}/table", headers=headers, params={"page": 3, "page_size": 1}))
    assert isinstance(first["columns"], list)
    assert first["key_columns"] == ["category"]
    assert first["run_id"] == run_id
    assert first["total_rows"] == second["total_rows"] == 2
    assert first["artifact_sha256"] == second["artifact_sha256"]
    assert first["units"]["total_amount_cny"] == "CNY"
    assert {first["rows"][0]["row_key"], second["rows"][0]["row_key"]} == {"数码", "食品"}
    assert third["rows"] == []
    row = _ok(client.get(f"{url}/row-evidence", headers=headers, params={"artifact_id": "table", "row_key": "数码"}))
    assert row["values"]["category"] == "数码"
    assert row["values"]["total_amount_cny"] == "30"
    assert all(ref["artifact_sha256"] == first["artifact_sha256"] for ref in row["evidence"])

    ticket_count = len(executor.tickets)
    follow_up = _ok(client.post("/api/runs/row-followup", headers=headers, json={
        "run_id": run_id, "artifact_id": "table", "row_key": "数码", "question": "数码这一行是怎么算的？",
    }), 202)
    assert follow_up["route"] == "row_followup"
    assert follow_up["status"] == "RUNNING"
    assert follow_up["thread_id"] == session["thread_id"]
    follow_id = follow_up["run_id"]
    assert follow_id != run_id
    assert _events(client, follow_id, headers)[-1]["status"] == "SUCCEEDED"
    follow_detail = _ok(client.get(f"/api/runs/{follow_id}", headers=headers))
    assert follow_detail["parent_run_id"] == run_id
    assert follow_detail["row_evidence"]["container_triggered"] is False
    assert follow_detail["row_evidence"]["model_call_count"] == 0
    assert follow_detail["row_evidence"]["values"] == row["values"]
    assert len(executor.tickets) == ticket_count
    assert [run["run_id"] for run in _ok(client.get("/api/runs", headers=headers))["runs"]] == [
        follow_id, run_id,
    ]


def test_order_followup_reuses_active_dataset_and_revises_refund_filter(api):
    client, _, _, _ = api
    _, headers = _session(client)
    source_id = _retail_run(client, headers)
    assert _events(client, source_id, headers)[-1]["status"] == "SUCCEEDED"
    handle = _ok(_submit(client, headers, "按原口径重新汇总，这次包含退款"), 202)
    assert _events(client, handle["run_id"], headers)[-1]["status"] == "SUCCEEDED"
    row = _ok(client.get(
        f'/api/runs/{handle["run_id"]}/row-evidence', headers=headers,
        params={"artifact_id": "table", "row_key": "数码"},
    ))
    assert row["values"]["total_amount_cny"] == "40"
    assert row["values"]["row_count"] == 2
    assert not any(item["column_id"] == "c07" for item in row["basis_card"]["filters"])


def test_registered_artifact_downloads_are_hash_verified(api):
    client, _, store, _ = api
    session, headers = _session(client)
    run_id = _retail_run(client, headers)
    assert _events(client, run_id, headers)[-1]["status"] == "SUCCEEDED"
    url = f"/api/runs/{run_id}"
    artifacts = {record["name"]: record for record in _ok(client.get(url, headers=headers))["artifacts"]}
    for name in ("manifest.json", "table.json", "replay.json"):
        response = client.get(f"{url}/artifacts/{name}", params={"session_id": session["session_id"]})
        assert response.status_code == 200, response.text
        assert sha256(response.content).hexdigest() == artifacts[name]["sha256"]
        assert len(response.content) == artifacts[name]["size_bytes"]
    _error(client.get(f"{url}/artifacts/retail_orders.csv", headers=headers), 404, "NOT_FOUND")
    _error(client.get(f"{url}/artifacts/unindexed.json", headers=headers), 404, "NOT_FOUND")
    table = store.get_artifact_for_session(run_id, "table.json", session["session_id"])
    Path(table["path"]).write_bytes(b"{}")
    for target in (f"{url}/artifacts/table.json", f"{url}/table", f"{url}/row-evidence?artifact_id=table&row_key=食品"):
        _error(client.get(target, headers=headers), 400, "SCHEMA_INVALID")


def test_row_evidence_rejects_exact_copy_outside_publication(api, tmp_path):
    client, _, store, _ = api
    session, headers = _session(client)
    run_id = _retail_run(client, headers)
    assert _events(client, run_id, headers)[-1]["status"] == "SUCCEEDED"
    table = store.get_artifact_for_session(run_id, "table.json", session["session_id"])
    outside = tmp_path / "table.json"
    outside.write_bytes(Path(table["path"]).read_bytes())
    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "UPDATE artifacts SET path = ? WHERE run_id = ? AND name = ?",
            (str(outside), run_id, "table.json"),
        )

    url = f"/api/runs/{run_id}"
    for target in (f"{url}/artifacts/table.json", f"{url}/row-evidence?artifact_id=table&row_key=食品"):
        response = client.get(target, headers=headers)
        _error(response, 400, "SCHEMA_INVALID")
        assert response.json()["message"] == "Artifact is outside its publication directory"


def test_replay_pins_inputs_and_persisted_results_survive_restart(setup):
    app_factory, _, executor = setup
    with TestClient(app_factory()) as client:
        _, headers = _session(client)
        original_id = _retail_run(client, headers)
        assert _events(client, original_id, headers)[-1]["status"] == "SUCCEEDED"
        original_url = f"/api/runs/{original_id}"
        original = _ok(client.get(original_url, headers=headers))
        assert original["stale_inputs"] is False
        _ok(_upload(client, headers, UPDATED_RETAIL), 201)
        stale_original = _ok(client.get(original_url, headers=headers))
        assert stale_original == {**original, "stale_inputs": True}
        replay = _ok(client.post(f"{original_url}/replay", headers=headers), 202)
        assert replay == {"run_id": replay["run_id"], "parent_run_id": original_id, "status": "RUNNING"}
        assert replay["run_id"] != original_id
        assert _events(client, replay["run_id"], headers)[-1]["status"] == "SUCCEEDED"
        replay_url = f'/api/runs/{replay["run_id"]}'
        replay_detail = _ok(client.get(replay_url, headers=headers))
        assert replay_detail["manifest"]["dataset_hashes"] == original["manifest"]["dataset_hashes"]
        row = _ok(client.get(f"{replay_url}/row-evidence", headers=headers, params={"artifact_id": "table", "row_key": "数码"}))
        assert row["values"]["total_amount_cny"] == "30"
        trace = _ok(client.get(f"{original_url}/trace", headers=headers))
        assert trace["trace_records"]

    with TestClient(app_factory()) as client:
        assert _ok(client.get(original_url, headers=headers)) == stale_original
        assert _ok(client.get(f"{original_url}/trace", headers=headers)) == trace
        assert _ok(client.get(replay_url, headers=headers)) == replay_detail
    assert executor.startups == 2


def test_startup_backfills_missing_terminal_events(setup):
    app_factory, store, _ = setup
    with TestClient(app_factory()) as client:
        session, headers = _session(client)

    cases = [
        ("SUCCEEDED", "row_followup", "row_followup", None, "verified_dsl", "SUCCEEDED", "FOLLOWUP"),
        ("SUCCEEDED", "clarification", None, None, None, "PAUSED", "CLARIFY"),
        ("FAILED", "failure", "dsl", "EXEC_ERROR", None, "FAILED", None),
        ("CANCELLED", "failure", "dsl", "CANCELLED", None, "CANCELLED", None),
        ("INTERRUPTED", None, "dsl", None, None, "INTERRUPTED", None),
    ]
    for index, (status, kind, route, reason, level, _, _) in enumerate(cases):
        run_id = f"run_missing_terminal_{index}"
        store.create_run(
            run_id, session_id=session["session_id"], thread_id=session["thread_id"],
            outcome_kind=kind, route=route, verification_level=level,
        )
        store.append_run_event(run_id, event_type="enter", state=None, status="running", payload={})
        store.finish_run(run_id, status, error_code=reason, error_hint="private detail" if reason else None)

    with TestClient(app_factory()) as client:
        for index, (_, kind, route, reason, level, status, state) in enumerate(cases):
            event, = _events(client, f"run_missing_terminal_{index}", headers, after_seq=1)
            assert (event["event_seq"], event["event_type"], event["status"], event["state"]) == (
                2, "terminal", status, state,
            )
            payload = {"outcome_kind": kind, "route": route}
            if reason is not None:
                payload["reason_code"] = reason
            if level is not None:
                payload["verification_level"] = level
            assert event["payload"] == payload


def test_trace_preserves_records_and_events_with_truncated_utf8(api):
    client, _, store, _ = api
    session, headers = _session(client)
    run_id = _retail_run(client, headers)
    events = _events(client, run_id, headers)
    assert events[-1]["status"] == "SUCCEEDED"
    url = f"/api/runs/{run_id}/trace"
    original = _ok(client.get(url, headers=headers))
    assert original["trace_records"]
    assert original["events"] == events
    run = store.get_run_for_session(run_id, session["session_id"])
    with Path(run["trace_path"]).open("ab") as stream:
        stream.write(b'{"truncated":"\xe4\xb8')

    assert _ok(client.get(url, headers=headers)) == original


@pytest.mark.parametrize("option", ["cumulative_return", "max_drawdown"])
def test_resume_clarification_is_single_use_and_executes_selected_metric(api, option):
    client, _, _, executor = api
    session, headers = _session(client)
    handle, prompt = _paused_run(client, headers)
    assert prompt["source_run_id"] == handle["run_id"]
    assert prompt["clarification_fields"] == ["metric"]
    assert {o["id"]: (o["label"], o["impact"]) for o in prompt["options"]} == {
        "cumulative_return": ("按累计收益最高排名", "采用样本区间累计收益比较各资产表现"),
        "max_drawdown": ("按最大回撤最小排名", "采用样本区间最大回撤衡量下行风险"),
    }
    detail = _ok(client.get(f'/api/runs/{handle["run_id"]}', headers=headers))
    assert detail["answer"]["outcome"]["reason_code"] == "ambiguous_metric"
    assert detail["pending_interrupt"]["interrupt_id"] == prompt["interrupt_id"]
    _error(_submit(client, headers, prompt["question"]), 409, "PENDING_CLARIFICATION")
    thread_url = f'/api/threads/{session["thread_id"]}'
    barrier = Barrier(4)

    def attempt():
        barrier.wait(timeout=15)
        return client.post(f"{thread_url}/resume", headers=headers, json={
            "interrupt_id": prompt["interrupt_id"], "selected_option": option, "clarifications": {},
        })

    with ThreadPoolExecutor(max_workers=4) as pool:
        attempts = [pool.submit(attempt) for _ in range(4)]
        responses = [attempt.result(15) for attempt in attempts]
    admitted, = [response for response in responses if response.status_code == 202]
    for response in responses:
        if response is not admitted:
            _error(response, 409, "INTERRUPT_CONFLICT")
    resumed = admitted.json()
    assert resumed["interrupt_id"] == prompt["interrupt_id"]
    assert resumed["run_id"] != handle["run_id"]
    assert _events(client, resumed["run_id"], headers)[-1]["status"] == "SUCCEEDED"
    detail = _ok(client.get(f'/api/runs/{resumed["run_id"]}', headers=headers))
    assert detail["verification_level"] == "verified_dsl"
    assert detail["parent_run_id"] == handle["run_id"]
    dsl_ticket, = [ticket for mode, _, ticket in executor.tickets if mode == "dsl_run"]
    assert option in json.dumps(dsl_ticket["plan"])
    state = _ok(client.get(f'/api/sessions/{session["session_id"]}/state', headers=headers))
    assert state["pending_interrupt"] is None
    assert state["summary"]["confirmed_clarifications"] == {"metric": option}


def test_duplicate_time_clarification_fails_resume_and_restores_confirmations(api, monkeypatch):
    client, app, _, _ = api
    session, headers = _session(client)
    dataset = _ok(_upload(client, headers), 201)
    feedback = []

    def clarify(plan_in, *, retry_feedback, **kwargs):
        feedback.append(retry_feedback)
        return TerminalDecision(
            route="decision",
            decision=BoundaryPair(status="clarification", reason_code="ambiguous_metric"),
            detail_ids=["time_range"],
        )

    monkeypatch.setattr(app.state.runtime.planner, "propose_plan", clarify)
    run = _ok(_submit(client, headers, "最近的 amount_cny 总和是多少？", [dataset["dataset_id"]]), 202)
    events = _events(client, run["run_id"], headers)
    assert events[-1]["status"] == "PAUSED"
    prompt = next(event["payload"] for event in events if event["event_type"] == "clarification")
    assert "2025-10-03 至 2025-11-04" in prompt["prompt_text"]

    resumed = _ok(client.post(f'/api/threads/{session["thread_id"]}/resume', headers=headers, json={
        "interrupt_id": prompt["interrupt_id"], "clarifications": {"time_range": "最近20天"},
    }), 202)
    terminal = _events(client, resumed["run_id"], headers)[-1]
    assert terminal["status"] == "FAILED"
    assert terminal["payload"]["reason_code"] == "POLICY_DENIED"
    assert any(item and "[already_confirmed] at detail_ids" in item for item in feedback)
    state = _ok(client.get(f'/api/sessions/{session["session_id"]}/state', headers=headers))
    assert state["pending_interrupt"] is None
    assert state["summary"]["confirmed_clarifications"] == {}


def test_cancel_clarification(api):
    client, _, _, _ = api
    session, headers = _session(client)
    _, prompt = _paused_run(client, headers)
    thread_url = f'/api/threads/{session["thread_id"]}'
    assert _ok(client.post(f"{thread_url}/cancel-clarification", headers=headers, json={
        "interrupt_id": prompt["interrupt_id"],
    })) == {"thread_id": session["thread_id"], "status": "CANCELLED"}
    _error(client.post(f"{thread_url}/resume", headers=headers, json={
        "interrupt_id": prompt["interrupt_id"], "selected_option": "cumulative_return",
    }), 409, "INTERRUPT_CONFLICT")


def test_cancel_active_run_and_protect_inputs_until_cleanup(api):
    client, _, _, executor = api
    session, headers = _session(client)
    executor.block_dsl = True
    run_id = _retail_run(client, headers)
    assert executor.entered.wait(15)
    dataset_url = f'/api/sessions/{session["session_id"]}/datasets/retail_orders'
    _error(client.delete(dataset_url, headers=headers), 409, "EXECUTION_SLOT_BUSY")
    assert _ok(client.post(f"/api/runs/{run_id}/cancel", headers=headers)) == {
        "run_id": run_id, "cancel_requested": True,
    }
    assert executor.cancel_seen.wait(15)
    assert _ok(client.get("/api/health"))["slot_busy"] is True
    executor.release.set()
    assert _events(client, run_id, headers)[-1]["status"] == "CANCELLED"
    assert _ok(client.get(f"/api/runs/{run_id}", headers=headers))["status"] == "CANCELLED"
    _ok(client.delete(dataset_url, headers=headers))


def test_cross_session_access_is_denied(api):
    client, _, _, _ = api
    owner, headers = _session(client)
    outsider, other_headers = _session(client, "session_other")
    run_id = _retail_run(client, headers)
    assert _events(client, run_id, headers)[-1]["status"] == "SUCCEEDED"
    _, prompt = _paused_run(client, headers)
    session_url = f'/api/sessions/{owner["session_id"]}'
    outsider_url = f'/api/sessions/{outsider["session_id"]}'
    url = f"/api/runs/{run_id}"
    thread_url = f'/api/threads/{owner["thread_id"]}'
    targets = [
        ("GET", f"{session_url}/state", {}),
        ("DELETE", session_url, {}),
        ("GET", f"{session_url}/datasets", {}),
        ("POST", f"{session_url}/datasets/retail_orders/profile", {}),
        ("DELETE", f"{session_url}/datasets/retail_orders", {}),
        ("POST", f"{outsider_url}/datasets/retail_orders/profile", {}),
        ("DELETE", f"{outsider_url}/datasets/retail_orders", {}),
        ("GET", url, {}),
        ("GET", f"{url}/events", {}),
        ("GET", f"{url}/table", {}),
        ("GET", f"{url}/row-evidence", {"params": {"artifact_id": "table", "row_key": "数码"}}),
        ("GET", f"{url}/artifacts/table.json", {}),
        ("GET", f"{url}/trace", {}),
        ("POST", f"{url}/replay", {}),
        ("POST", f"{url}/cancel", {}),
        ("POST", f"{thread_url}/resume", {
            "json": {"interrupt_id": prompt["interrupt_id"], "selected_option": "cumulative_return"},
        }),
        ("POST", f"{thread_url}/cancel-clarification", {"json": {"interrupt_id": prompt["interrupt_id"]}}),
        ("POST", "/api/runs/row-followup", {"json": {"run_id": run_id, "artifact_id": "table", "row_key": "数码"}}),
    ]
    for method, path, options in targets:
        _error(client.request(method, path, headers=other_headers, **options), 403, "POLICY_DENIED")
    for suffix in ("events", "artifacts/table.json"):
        _error(client.get(f"{url}/{suffix}"), 403, "POLICY_DENIED")
        _error(client.get(f"{url}/{suffix}", params={"session_id": outsider["session_id"]}), 403, "POLICY_DENIED")
        _error(client.get(f"{url}/{suffix}", params={"session_id": owner["session_id"]}, headers=other_headers),
               403, "POLICY_DENIED")
    _error(client.get("/api/runs/run_missing", headers=headers), 404, "NOT_FOUND")
    _error(client.get("/api/runs", headers={"X-Session-Id": "a" * 129}), 403, "POLICY_DENIED")


def test_python_requires_explicit_approval_bound_to_each_run(api):
    client, _, _, executor = api
    _, headers = _session(client)
    scenario = _scenario(client, headers, "python_audited_demo")
    dataset_ids = [d["dataset_id"] for d in scenario["datasets"]]
    denied = _ok(_submit(client, headers, scenario["question"], dataset_ids, authorize_python=False), 202)
    denied_id = denied["run_id"]
    assert _events(client, denied_id, headers)[-1]["status"] == "FAILED"
    assert _ok(client.get(f"/api/runs/{denied_id}", headers=headers))["error_code"] == "POLICY_DENIED"
    assert not [ticket for mode, _, ticket in executor.tickets if mode == "python_run"]

    approvals = set()
    for _ in range(2):
        run_id = _ok(_submit(
            client, headers, scenario["question"], dataset_ids, authorize_python=True,
        ), 202)["run_id"]
        terminal = _events(client, run_id, headers)[-1]
        assert terminal["status"] == "SUCCEEDED", terminal
        detail = _ok(client.get(f"/api/runs/{run_id}", headers=headers))
        assert detail["verification_level"] == "sandbox_audited"
        assert detail["route"] == "python"
        ticket, = [ticket for mode, owner, ticket in executor.tickets if mode == "python_run" and owner == run_id]
        assert ticket["intent"]["approval_id"]
        approvals.add(ticket["intent"]["approval_id"])
    assert len(approvals) == 2


def _publish_python_table(api, monkeypatch, headers, fields, key_columns, rows, *, total_rows=None):
    client, app, _, _ = api
    scenario = _scenario(client, headers, "python_audited_demo")
    runtime = app.state.runtime
    python_intent = runtime.planner._python_intent

    def table_intent(plan_in, approvals):
        intent = python_intent(plan_in, approvals)
        intent.result = OutputSpec(
            kind="table", source=intent.result.source, fields=fields, key_columns=key_columns, order_by=[], chart=None,
        )
        return intent

    total_rows = len(rows) if total_rows is None else total_rows
    truncated = len(rows) < total_rows
    table = {
        "columns": {field.field: {"type": field.type} for field in fields},
        "key_columns": key_columns, "units": {}, "total_rows": total_rows, "truncated": truncated, "rows": rows,
    }
    summary = {"output": {"kind": "table", "status": "ok", "total_rows": total_rows, "truncated": truncated}}
    candidate = Candidate(python=(
        "def run(in_dir, out_dir, context):\n"
        f"    (out_dir / 'result.json').write_text({json.dumps(summary)!r}, encoding='utf-8')\n"
        f"    (out_dir / 'table.json').write_text({json.dumps(table, separators=(',', ':'))!r}, encoding='utf-8')\n"
    ))
    monkeypatch.setattr(runtime.planner, "_python_intent", table_intent)
    monkeypatch.setattr(runtime._graph_options["codegen"], "generate_code", lambda _: candidate)
    run_id = _ok(_submit(
        client, headers, scenario["question"], [d["dataset_id"] for d in scenario["datasets"]], authorize_python=True,
    ), 202)["run_id"]
    terminal = _events(client, run_id, headers)[-1]
    assert terminal["status"] == "SUCCEEDED", terminal
    return run_id


@pytest.mark.parametrize(("kind", "keys", "tokens", "selected"), [
    ("string", ('["ordinary"]', "ordinary"), ('"[\\"ordinary\\"]"', '"ordinary"'), 0),
    ("integer", (9007199254740992, 9007199254740993), ("[9007199254740992]", "[9007199254740993]"), 1),
])
def test_table_row_key_tokens_round_trip_losslessly(api, monkeypatch, kind, keys, tokens, selected):
    client, _, _, _ = api
    _, headers = _session(client)
    fields = [
        ResultField(field="item", source_field="item", type=kind, unit=None, nullable=False),
        ResultField(field="amount", source_field="amount", type="integer", unit=None, nullable=False),
    ]
    rows = [{"item": keys[0], "amount": 31}, {"item": keys[1], "amount": 53}]
    run_id = _publish_python_table(api, monkeypatch, headers, fields, ["item"], rows)
    url = f"/api/runs/{run_id}"
    table = _ok(client.get(f"{url}/table", headers=headers))
    assert table["row_key_tokens"] == list(tokens)

    row_lookup = {"artifact_id": "table", "row_key_json": table["row_key_tokens"][selected]}
    evidence = _ok(client.get(f"{url}/row-evidence", headers=headers, params=row_lookup))
    assert evidence["values"] == rows[selected]
    followup = _ok(client.post("/api/runs/row-followup", headers=headers, json={
        "run_id": run_id, **row_lookup,
    }), 202)
    followup_id = followup["run_id"]
    assert _events(client, followup_id, headers)[-1]["status"] == "SUCCEEDED"
    detail = _ok(client.get(f"/api/runs/{followup_id}", headers=headers))
    assert detail["row_evidence"]["values"] == rows[selected]


def test_python_row_followup_uses_declared_key_and_reports_audit_limit(api, monkeypatch):
    client, _, _, executor = api
    _, headers = _session(client)
    fields = [
        ResultField(field=name, source_field=name, type=kind, unit=None, nullable=False)
        for name, kind in (("category", "string"), ("row_key", "string"), ("amount", "integer"))
    ]
    rows = [
        {"category": "first", "row_key": "second", "amount": 10},
        {"category": "second", "row_key": "other", "amount": 20},
    ]
    run_id = _publish_python_table(api, monkeypatch, headers, fields, ["category"], rows)
    page = _ok(client.get(f"/api/runs/{run_id}/table", headers=headers))
    assert page["rows"] == rows
    assert page["key_columns"] == ["category"]
    assert page["row_key_tokens"] == ['"first"', '"second"']

    ticket_count = len(executor.tickets)
    followup = _ok(client.post("/api/runs/row-followup", headers=headers, json={
        "run_id": run_id, "artifact_id": "table", "row_key": "second",
    }), 202)
    followup_id = followup["run_id"]
    assert _events(client, followup_id, headers)[-1]["status"] == "SUCCEEDED"
    evidence = _ok(client.get(f"/api/runs/{followup_id}", headers=headers))["row_evidence"]
    assert evidence["values"] == rows[1]
    assert {ref["entry_id"] for ref in evidence["evidence"]} == {"second"}
    basis = next(block for block in evidence["answer"]["blocks"] if block["claim_id"] == "basis")
    assert "结果通过沙箱隔离、结构、类型、单位和已声明不变量检查，公式与数值未经独立复算。" in basis["text"]
    assert evidence["container_triggered"] is False
    assert evidence["model_call_count"] == 0
    assert len(executor.tickets) == ticket_count


def test_delete_session_cleans_data_runs_and_checkpoints(api):
    client, app, store, _ = api
    owner, headers = _session(client, "sess_delete_me", title="待删除会话")
    keeper, keeper_headers = _session(client, "sess_keep_me", title="保留会话")
    run_id = _retail_run(client, headers)
    assert _events(client, run_id, headers)[-1]["status"] == "SUCCEEDED"
    _ok(_upload(client, keeper_headers), 201)

    owner_dataset = store.get_dataset_for_session(owner["session_id"], "retail_orders")
    keeper_dataset = store.get_dataset_for_session(keeper["session_id"], "retail_orders")
    assert owner_dataset["stored_path"] == keeper_dataset["stored_path"]
    shared_snapshot = Path(owner_dataset["stored_path"])
    assert shared_snapshot.exists()

    # Upload an exclusive dataset only in owner session so its snapshot is also removed.
    exclusive = _ok(
        _upload(client, headers, b"region,amount\nEast,10\n", dataset_id="only_owner", filename="only_owner.csv"),
        201,
    )
    exclusive_row = store.get_dataset_for_session(owner["session_id"], exclusive["dataset_id"])
    exclusive_snapshot = Path(exclusive_row["stored_path"])
    assert exclusive_snapshot.exists()

    published_dir = Path(store.get_run_for_session(run_id, owner["session_id"])["published_dir"])
    assert published_dir.exists()

    deleted = _ok(client.delete(f'/api/sessions/{owner["session_id"]}', headers=headers))
    assert deleted == {"deleted": True, "session_id": owner["session_id"]}

    remaining_ids = [s["session_id"] for s in _ok(client.get("/api/sessions"))["sessions"]]
    assert owner["session_id"] not in remaining_ids
    assert keeper["session_id"] in remaining_ids
    _error(client.get(f'/api/sessions/{owner["session_id"]}/state', headers=headers), 404, "NOT_FOUND")
    assert not published_dir.exists()
    assert not exclusive_snapshot.exists()
    assert shared_snapshot.exists()
    with sqlite3.connect(app.state.runtime.checkpoint_db_path) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?",
            (owner["thread_id"],),
        ).fetchone()[0]
    assert count == 0


def test_rename_session_updates_title_and_enforces_ownership(api):
    client, _, _, _ = api
    owner, headers = _session(client, "sess_rename_me", title="初始会话")
    _, other_headers = _session(client, "sess_other_user", title="其他会话")

    renamed = _ok(
        client.patch(
            f'/api/sessions/{owner["session_id"]}',
            headers=headers,
            json={"title": "  Q3 营收与毛利分析  "},
        ),
    )
    assert renamed["title"] == "Q3 营收与毛利分析"

    sessions = {s["session_id"]: s for s in _ok(client.get("/api/sessions"))["sessions"]}
    assert sessions[owner["session_id"]]["title"] == "Q3 营收与毛利分析"

    _error(
        client.patch(
            f'/api/sessions/{owner["session_id"]}',
            headers=other_headers,
            json={"title": "越权改名"},
        ),
        403,
        "POLICY_DENIED",
    )

    _error(
        client.patch(
            f'/api/sessions/{owner["session_id"]}',
            headers=headers,
            json={"title": "   "},
        ),
        400,
        "INPUT_INVALID",
    )

    cleared = _ok(
        client.patch(
            f'/api/sessions/{owner["session_id"]}',
            headers=headers,
            json={"title": None},
        ),
    )
    assert cleared["title"] is None

    # Empty PATCH must preserve the existing title rather than clearing it (L2).
    _ok(client.patch(f'/api/sessions/{owner["session_id"]}', headers=headers, json={"title": "保留名称"}))
    unchanged = _ok(client.patch(f'/api/sessions/{owner["session_id"]}', headers=headers, json={}))
    assert unchanged["title"] == "保留名称"

    # CORS preflight allows PATCH from local dev origin (L4).
    preflight = client.options(
        f'/api/sessions/{owner["session_id"]}',
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "PATCH",
            "Access-Control-Request-Headers": "X-Session-Id, Content-Type",
        },
    )
    assert preflight.status_code == 200
    assert "PATCH" in preflight.headers.get("access-control-allow-methods", "")


def test_rename_session_rejects_recreated_thread_mismatch(api):
    client, _, store, _ = api
    owner, headers = _session(client, "sess_recreate", title="旧会话")
    old_thread_id = owner["thread_id"]
    _ok(client.delete(f'/api/sessions/{owner["session_id"]}', headers=headers))
    recreated, _ = _session(client, "sess_recreate", title="重建会话")
    assert recreated["thread_id"] != old_thread_id

    with pytest.raises(LookupError):
        store.rename_session(owner["session_id"], "被旧请求改写", expected_thread_id=old_thread_id)
    assert store.get_session(owner["session_id"])["title"] == "重建会话"


def test_table_csv_export_preserves_64bit_int_and_all_rows(api):
    client, _, store, _ = api
    owner, headers = _session(client, "sess_csv_export", title="导出测试")
    big_int = 9007199254740993
    rows_csv = "id,label,amount\n" + "\n".join(
        f"{big_int + i},\"item, {i}\",{i * 10}" for i in range(25)
    ) + "\n"
    _ok(_upload(client, headers, rows_csv.encode("utf-8"), dataset_id="big_rows", filename="big_rows.csv"), 201)
    run_id = _retail_run(client, headers)
    assert _events(client, run_id, headers)[-1]["status"] == "SUCCEEDED"

    # Verify full-table CSV endpoint works on a verified retail run
    csv_resp = client.get(
        f"/api/runs/{run_id}/table.csv",
        params={"session_id": owner["session_id"]},
    )
    assert csv_resp.status_code == 200
    assert csv_resp.headers["X-DataPilot-Truncated"] == "false"
    assert csv_resp.headers["X-DataPilot-Total-Rows"] == csv_resp.headers["X-DataPilot-Published-Rows"]
    assert csv_resp.content.startswith(b"\xef\xbb\xbf")
    text = csv_resp.content.decode("utf-8-sig")
    lines = [line for line in text.splitlines() if line]
    assert len(lines) >= 2

    # Verify lossless 64-bit integer serialization directly through Publication.table_csv
    run_row = store.get_run_for_session(run_id, owner["session_id"])
    from agent_app.api.publications import Publication
    pub = Publication(store, run_row)
    orig_verified = pub._verified_table
    pub._verified_table = lambda _aid: (
        "table",
        None,
        ["big_id", "note"],
        {"rows": [{"big_id": big_int, "note": 'a, "b"'}, {"big_id": big_int + 1, "note": None}]},
    )
    try:
        _, raw_csv = pub.table_csv("table")
    finally:
        pub._verified_table = orig_verified
    decoded = raw_csv.decode("utf-8-sig")
    assert "9007199254740993" in decoded
    assert "9007199254740994" in decoded
    assert '"a, ""b"""' in decoded


def test_truncated_table_reports_published_row_count_on_pages_and_csv(api, monkeypatch):
    client, _, _, _ = api
    _, headers = _session(client)
    fields = [ResultField(field="id", source_field="id", type="integer", unit=None, nullable=False)]
    rows = [{"id": index} for index in range(1_000)]
    run_id = _publish_python_table(api, monkeypatch, headers, fields, ["id"], rows, total_rows=2_400)
    url = f"/api/runs/{run_id}"

    page = _ok(client.get(f"{url}/table", headers=headers, params={"page": 2, "page_size": 5}))
    assert [row["id"] for row in page["rows"]] == list(range(5, 10))
    assert (page["published_rows"], page["total_rows"], page["truncated"]) == (1_000, 2_400, True)

    response = client.get(f"{url}/table.csv", headers={**headers, "Origin": "http://localhost:5173"})
    assert response.status_code == 200
    expected_headers = {
        "X-DataPilot-Total-Rows": "2400",
        "X-DataPilot-Published-Rows": "1000",
        "X-DataPilot-Truncated": "true",
    }
    assert {name: response.headers[name] for name in expected_headers} == expected_headers
    assert set(response.headers["Access-Control-Expose-Headers"].split(", ")) == set(expected_headers)
    csv_rows = list(csv.DictReader(StringIO(response.content.decode("utf-8-sig"))))
    assert csv_rows == [{"id": str(row["id"])} for row in rows]


def test_session_state_does_not_block_during_running_run(api):
    client, _, _, executor = api
    owner, headers = _session(client, "sess_nonblock", title="非阻塞状态测试")
    executor.block_dsl = True
    try:
        run_id = _retail_run(client, headers)
        assert executor.entered.wait(timeout=5.0), "DSL run never entered blocked state"
        t0 = monotonic()
        state = _ok(client.get(f'/api/sessions/{owner["session_id"]}/state', headers=headers))
        elapsed = monotonic() - t0
        assert elapsed < 2.0, f"/state blocked for {elapsed:.2f}s while run was RUNNING"
        matching = [r for r in state["runs"] if r["run_id"] == run_id]
        assert len(matching) == 1
        assert matching[0]["status"] == "RUNNING"
    finally:
        executor.release.set()
        executor.block_dsl = False
    assert _events(client, run_id, headers)[-1]["status"] == "SUCCEEDED"


@pytest.mark.parametrize("header, expected", [
    ("品类,销售额", ["按品类汇总销售额", "汇总销售额"]),
    ("订单编号,净值", []),
])
def test_planning_failures_use_only_frozen_profile_for_suggestions(api, monkeypatch, header, expected):
    from agent_app.dsl.validator import PlanFeedbackDetail, PlanValidationError

    client, app, _, executor = api
    session, headers = _session(client)
    planner = app.state.runtime.planner
    attempts = []

    def reject(plan_in, *, retry_feedback, retry_index, **kwargs):
        attempts.append((plan_in.question, retry_index, retry_feedback))
        if retry_index < 2:
            raise PlanValidationError("POLICY_DENIED", "Fixture policy rejection")
        raise PlanValidationError(
            "SCHEMA_INVALID", "Fixture missing route",
            feedback=PlanFeedbackDetail("missing_field", "route", "Supply the required field."),
        )

    monkeypatch.setattr(planner, "propose_plan", reject)
    rows = "食品,40\n数码,30" if expected else "123,40\n456,30"
    data = f"门店,成交金额\n{header}\n{rows}\n".encode()
    dataset = _ok(_upload(client, headers, data, dataset_id="retail"), 201)
    options_url = f"/api/sessions/{session['session_id']}/datasets/{dataset['dataset_id']}/options"
    _ok(client.patch(options_url, headers=headers, json={"header_row": 2, "auto_profile": False}))

    question = "你好，帮我按品类汇总销售额"
    run = _ok(_submit(client, headers, question, [dataset["dataset_id"]]), 202)
    assert run["status"] == "RUNNING"
    run_url = f"/api/runs/{run['run_id']}"
    events = _events(client, run["run_id"], headers)
    codes = [e["payload"]["reason_code"] for e in events if e["state"] == "PLAN" and e["event_type"] == "exit"]
    assert codes == ["POLICY_DENIED", "POLICY_DENIED", "SCHEMA_INVALID"]
    assert [attempt[:2] for attempt in attempts] == [(question, 0), (question, 1), (question, 2)]
    assert events[-1]["status"] == "FAILED"
    assert events[-1]["payload"]["failure_stage"] == "PLAN"
    assert [ticket[0] for ticket in executor.tickets].count("profile") == 1
    detail = _ok(client.get(run_url, headers=headers))
    assert detail["error_hint"] == "SCHEMA_INVALID: [missing_field] at route. Supply the required field."
    assert detail["failure_stage"] == "PLAN"
    assert detail["failure_suggestions"] == expected

    _ok(client.patch(options_url, headers=headers, json={"header_row": 1}))
    different = _ok(_upload(client, headers, "城市,实付金额\n上海,10\n".encode(), dataset_id="other"), 201)
    assert different["dataset_id"] != dataset["dataset_id"]
    assert _ok(client.get(run_url, headers=headers))["failure_suggestions"] == expected


@pytest.mark.parametrize("stage", ["PROFILE", "CODEGEN"])
def test_nonplanning_schema_failure_keeps_terminal_stage(api, monkeypatch, stage):
    from agent_app.graph import m1_graph
    from agent_app.sandbox.profile_runner import ProfileExecutionError

    client, app, _, executor = api
    session, headers = _session(client)
    if stage == "PROFILE":
        def invalid_profile(*args, **kwargs):
            raise ProfileExecutionError("SCHEMA_INVALID", "Bad profile schema")

        dataset = _ok(_upload(client, headers, "品类,销售额\n食品,40\n".encode(), dataset_id="sales"), 201)
        monkeypatch.setattr(m1_graph, "run_profile_dataset", invalid_profile)
        question = "按品类汇总销售额"
        datasets = [dataset["dataset_id"]]
    else:
        scenario = _scenario(client, headers, "python_audited_demo")
        question = scenario["question"]
        datasets = [dataset["dataset_id"] for dataset in scenario["datasets"]]
        options = app.state.runtime._graph_options
        monkeypatch.setitem(options, "max_heals", 0)
        monkeypatch.setattr(options["codegen"], "generate_code", lambda _: {})

    run_id = _ok(_submit(client, headers, question, datasets, authorize_python=stage == "CODEGEN"), 202)["run_id"]
    terminal = _events(client, run_id, headers)[-1]
    assert terminal["status"] == "FAILED"
    assert terminal["payload"]["reason_code"] == "SCHEMA_INVALID"
    assert terminal["payload"]["failure_stage"] == stage
    details = _ok(client.get(f"/api/runs/{run_id}", headers=headers))
    assert details["failure_stage"] == stage
    assert details["failure_suggestions"] == []
    state = _ok(client.get(f"/api/sessions/{session['session_id']}/state", headers=headers))
    assert next(run for run in state["runs"] if run["run_id"] == run_id)["failure_stage"] == stage
    assert not [ticket for mode, _, ticket in executor.tickets if mode in {"dsl_run", "python_run"}]
