"""M4 Step 4 tests: standard MCP Server on FastAPI Streamable HTTP & shared execution slot (RFC §1 & §7)."""

from __future__ import annotations

import asyncio
import json
import runpy
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, LATEST_PROTOCOL_VERSION

from agent_app.api import mcp_server
from agent_app.api.app import create_app
from agent_app.runtime_core.metrics import DSL_ENGINE_VERSION, list_financial_metrics
from agent_app.sandbox.executor import SandboxInfraError
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv
from test_m4_step2_api import IMAGE, LocalExecutor, REPO, _error, _events, _ok, _session, _upload

_NAV_CSV = (
    "date,asset_id,company_id,nav,benchmark_close,risk_free_daily\n"
    "2025-01-02,A01,C01,1.00,100.0,0.0001\n"
    "2025-01-03,A01,C01,1.10,105.0,0.0001\n"
    "2025-01-06,A01,C01,0.99,102.0,0.0001\n"
    "2025-01-07,A01,C01,1.15,108.0,0.0001\n"
).encode("utf-8")

_MULTI_NAV = (
    b"date,Asset_ID,segment,nav\n"
    b"2025-01-01,A01,101,1.00\n"
    b"2025-01-02,A01,101,1.10\n"
    b"2025-01-03,A02,202,2.00\n"
    b"2025-01-04,A02,202,2.40\n"
)
_SINGLE_NAV = b"date,nav\n2025-01-01,1.00\n2025-01-02,1.10\n"


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _LiveUvicornServer:
    def __init__(self, app, port: int) -> None:
        self.config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.base_url = f"http://127.0.0.1:{port}"

    def __enter__(self) -> "_LiveUvicornServer":
        self.thread.start()
        deadline = time.monotonic() + 15.0
        while not self.server.started:
            assert time.monotonic() < deadline, "Uvicorn test server failed to start"
            time.sleep(0.05)
        return self

    def __exit__(self, *args) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10.0)


def _tool_json(result) -> dict:
    assert not result.isError, f"Unexpected MCP tool error: {result.content}"
    assert isinstance(result.structuredContent, dict)
    return result.structuredContent


def _tool_error(result, code):
    assert result.isError
    data = result.structuredContent
    assert isinstance(data, dict) and set(data) == {"code", "message"}
    assert data["code"] == code
    assert isinstance(data["message"], str) and data["message"]
    text, = [item.text for item in result.content if item.type == "text"]
    assert json.loads(text) == data
    return data["message"]


class _McpHttp:
    """Use the finite POST response stream so TestClient need not buffer an open GET stream."""

    def __init__(self, client):
        self.client = client
        self.headers = {"Accept": "application/json, text/event-stream"}
        initial = self._post({
            "id": 1, "method": "initialize", "params": {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "m4-regression", "version": "1"},
            },
        })
        self.headers["Mcp-Session-Id"] = initial.headers["Mcp-Session-Id"]
        self.headers["MCP-Protocol-Version"] = LATEST_PROTOCOL_VERSION
        self._post({"method": "notifications/initialized"}, 202)

    def _post(self, body, status=200):
        response = self.client.post("/mcp", json={"jsonrpc": "2.0", **body}, headers=self.headers)
        assert response.status_code == status, response.text
        return response

    def call(self, name, **arguments):
        response = self._post({"id": 2, "method": "tools/call", "params": {"name": name, "arguments": arguments}})
        messages = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        message, = [message for message in messages if message.get("id") == 2]
        return CallToolResult.model_validate(message["result"])

    def metric(self, session_id, dataset_id, **overrides):
        return self.call("run_dsl_metric", **{
            "session_id": session_id, "dataset_id": dataset_id, "metric_name": "cumulative_return",
            "fields": ["nav"], "date_column": "date", **overrides,
        })


@pytest.fixture
def backend(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)
    store = RunStore(tmp_path / "runs.sqlite")
    executor = LocalExecutor(store, tmp_path, entry)

    def app_factory(**options):
        return create_app(store=store, executor=executor, data_root=tmp_path, image_id=IMAGE, enable_rag=False, **options)

    return app_factory, store, executor


@pytest.fixture
def mcp_api(backend):
    app_factory, _, _ = backend
    app = app_factory()
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        yield client, app, _McpHttp(client)


def test_mcp_streamable_http_discovery_calls_auth_and_shared_slot(tmp_path: Path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    executor = LocalExecutor(store, tmp_path, entry)
    app = create_app(
        store=store,
        executor=executor,
        data_root=tmp_path,
        image_id=IMAGE,
        enable_rag=False,
        enable_mcp=True,
    )
    port = _free_loopback_port()

    async def _exercise(base_url: str) -> None:
        async with httpx.AsyncClient(base_url=base_url, timeout=15.0, trust_env=False) as web, httpx.AsyncClient(
            timeout=15.0, trust_env=False
        ) as mcp_http:
            health = (await web.get("/api/health")).json()
            assert health["ready"] is True
            assert health["mcp_endpoint"] == f"{base_url}/mcp"

            # Create two isolated sessions and upload NAV CSV into session A
            s1 = (await web.post("/api/sessions", json={"title": "MCP Owner"})).json()
            s2 = (await web.post("/api/sessions", json={"title": "MCP Intruder"})).json()
            sid1, tid1 = s1["session_id"], s1["thread_id"]
            sid2 = s2["session_id"]

            upload = await web.post(
                f"/api/sessions/{sid1}/datasets",
                headers={"X-Session-Id": sid1},
                files={"file": ("nav_daily.csv", _NAV_CSV, "text/csv")},
            )
            assert upload.status_code == 201
            ds_id = upload.json()["dataset_id"]

            # Connect with official standard MCP Streamable HTTP client to /mcp
            async with streamable_http_client(f"{base_url}/mcp", http_client=mcp_http) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as mcp_session:
                    await mcp_session.initialize()

                    # 1. tools/list discovers exact 3 RFC §7 tools
                    tools_resp = await mcp_session.list_tools()
                    names = {tool.name for tool in tools_resp.tools}
                    assert names == {"profile_dataset", "run_dsl_metric", "list_financial_metrics"}

                    # 2. list_financial_metrics matches same-version METRIC_REGISTRY verbatim
                    metrics_res = _tool_json(await mcp_session.call_tool("list_financial_metrics", {}))
                    assert metrics_res["engine_version"] == DSL_ENGINE_VERSION
                    assert metrics_res["metrics"] == list_financial_metrics()

                    # 3. profile_dataset works for authorized session/dataset
                    prof_res = _tool_json(
                        await mcp_session.call_tool(
                            "profile_dataset", {"session_id": sid1, "dataset_id": ds_id}
                        )
                    )
                    assert prof_res["dataset_id"] == ds_id
                    assert prof_res["profile"]["row_count"] == 4
                    assert len(prof_res["profile"]["columns"]) == 6

                    # 4. run_dsl_metric executes audited cumulative_return and returns verified_dsl + evidence
                    metric_res = _tool_json(
                        await mcp_session.call_tool(
                            "run_dsl_metric",
                            {
                                "session_id": sid1,
                                "dataset_id": ds_id,
                                "metric_name": "cumulative_return",
                                "fields": ["nav"],
                                "date_column": "date",
                                "filters": [
                                    {"column_id": "asset_id", "operator": "eq", "value": "A01"},
                                    {"column_id": "company_id", "operator": "eq", "value": "C01"},
                                ],
                            },
                        )
                    )
                    assert metric_res["verification_level"] == "verified_dsl"
                    assert metric_res["metric_name"] == "cumulative_return"
                    assert metric_res["result_sha256"]
                    assert metric_res["evidence"], "Expected verifiable evidence refs"
                    assert metric_res["metrics"][0]["canonical_value"] == "0.15"

                    # 5. Unauthorized dataset & unregistered metric are rejected (isError=True)
                    unauth_profile = await mcp_session.call_tool(
                        "profile_dataset", {"session_id": sid2, "dataset_id": ds_id}
                    )
                    _tool_error(unauth_profile, "POLICY_DENIED")

                    unauth_metric = await mcp_session.call_tool(
                        "run_dsl_metric",
                        {
                            "session_id": sid2,
                            "dataset_id": ds_id,
                            "metric_name": "cumulative_return",
                            "fields": ["nav"],
                            "date_column": "date",
                        },
                    )
                    _tool_error(unauth_metric, "POLICY_DENIED")

                    bad_metric = await mcp_session.call_tool(
                        "run_dsl_metric",
                        {
                            "session_id": sid1,
                            "dataset_id": ds_id,
                            "metric_name": "magic_unregistered_ratio",
                            "fields": ["nav"],
                        },
                    )
                    _tool_error(bad_metric, "POLICY_DENIED")

                    # 6. Three-way shared ExecutionSlot exclusion:
                    # Prepare a pending clarification in session 2 first so we can test Web + MCP + Resume concurrently!
                    upload2 = await web.post(
                        f"/api/sessions/{sid2}/datasets",
                        headers={"X-Session-Id": sid2},
                        files={"file": ("nav_daily.csv", _NAV_CSV, "text/csv")},
                    )
                    assert upload2.status_code == 201
                    ds2 = upload2.json()["dataset_id"]
                    pause_resp = await web.post(
                        "/api/runs",
                        headers={"X-Session-Id": sid2},
                        json={
                            "question": "表里哪只资产最好？直接给我一个唯一答案。",
                            "dataset_ids": [ds2],
                        },
                    )
                    assert pause_resp.status_code == 202
                    pause_run_id = pause_resp.json()["run_id"]
                    async with web.stream(
                        "GET", f"/api/runs/{pause_run_id}/events", headers={"X-Session-Id": sid2}
                    ) as stream:
                        async for _ in stream.aiter_lines():
                            pass
                    s2_state = (
                        await web.get(f"/api/sessions/{sid2}/state", headers={"X-Session-Id": sid2})
                    ).json()
                    pending = s2_state["pending_interrupt"]
                    assert pending is not None

                    # Now block DSL execution in session 1 so the shared slot stays occupied
                    executor.block_dsl = True
                    executor.entered.clear()
                    executor.release.clear()

                    web_submit = await web.post(
                        "/api/runs",
                        headers={"X-Session-Id": sid1},
                        json={
                            "question": "列出 2025-12-31 三个资产各自的净值，按资产 ID 升序返回。只读这一天的观测。",
                            "dataset_ids": [ds_id],
                        },
                    )
                    assert web_submit.status_code == 202
                    blocked_run_id = web_submit.json()["run_id"]
                    assert await asyncio.to_thread(executor.entered.wait, 10.0)

                    # While slot is held by Web run:
                    # (a) another Web submit gets 409 EXECUTION_SLOT_BUSY
                    busy_web = await web.post(
                        "/api/runs",
                        headers={"X-Session-Id": sid1},
                        json={"question": "列出 2025-12-31 三个资产各自的净值，按资产 ID 升序返回。只读这一天的观测。", "dataset_ids": [ds_id]},
                    )
                    assert busy_web.status_code == 409
                    assert busy_web.json()["code"] == "EXECUTION_SLOT_BUSY"

                    # (b) MCP profile_dataset and run_dsl_metric are rejected (slot busy)
                    busy_mcp_profile = await mcp_session.call_tool(
                        "profile_dataset", {"session_id": sid1, "dataset_id": ds_id}
                    )
                    _tool_error(busy_mcp_profile, "EXECUTION_SLOT_BUSY")

                    busy_mcp_metric = await mcp_session.call_tool(
                        "run_dsl_metric",
                        {
                            "session_id": sid1,
                            "dataset_id": ds_id,
                            "metric_name": "cumulative_return",
                            "fields": ["nav"],
                            "date_column": "date",
                        },
                    )
                    _tool_error(busy_mcp_metric, "EXECUTION_SLOT_BUSY")

                    # (c) Clarification resume in session 2 gets 409 EXECUTION_SLOT_BUSY
                    busy_resume = await web.post(
                        f"/api/threads/{s2['thread_id']}/resume",
                        headers={"X-Session-Id": sid2},
                        json={
                            "interrupt_id": pending["interrupt_id"],
                            "selected_option": "cumulative_return",
                        },
                    )
                    assert busy_resume.status_code == 409
                    assert busy_resume.json()["code"] == "EXECUTION_SLOT_BUSY"

                    # Release blocked run and wait for terminal cleanup
                    executor.block_dsl = False
                    executor.release.set()
                    async with web.stream(
                        "GET", f"/api/runs/{blocked_run_id}/events", headers={"X-Session-Id": sid1}
                    ) as stream:
                        async for _ in stream.aiter_lines():
                            pass

                    # After cleanup confirmed, both MCP and clarification resume succeed!
                    after_mcp = _tool_json(
                        await mcp_session.call_tool(
                            "profile_dataset", {"session_id": sid1, "dataset_id": ds_id}
                        )
                    )
                    assert after_mcp["dataset_id"] == ds_id

                    resumed = await web.post(
                        f"/api/threads/{s2['thread_id']}/resume",
                        headers={"X-Session-Id": sid2},
                        json={
                            "interrupt_id": pending["interrupt_id"],
                            "selected_option": "cumulative_return",
                        },
                    )
                    assert resumed.status_code == 202
                    resumed_run_id = resumed.json()["run_id"]
                    async with web.stream(
                        "GET", f"/api/runs/{resumed_run_id}/events", headers={"X-Session-Id": sid2}
                    ) as stream:
                        async for _ in stream.aiter_lines():
                            pass
                    assert tid1

    with _LiveUvicornServer(app, port) as server:
        asyncio.run(_exercise(server.base_url))


def test_grouped_mcp_metric_round_trips_through_web(mcp_api, backend):
    client, _, mcp = mcp_api
    _, store, _ = backend
    session, headers = _session(client)
    sid, tid = session["session_id"], session["thread_id"]
    dataset_id = _ok(_upload(client, headers, _MULTI_NAV, dataset_id="nav"), 201)["dataset_id"]

    result = _tool_json(mcp.metric(sid, dataset_id))
    asset_key, = result["table"]["key_columns"]
    assert {row[asset_key]: row["cumulative_return"] for row in result["table"]["rows"]} == {
        "A01": "0.1", "A02": "0.2",
    }
    run_id = result["run_id"]
    url = f"/api/runs/{run_id}"
    state = _ok(client.get(f"/api/sessions/{sid}/state", headers=headers))
    run, = [run for run in state["runs"] if run["run_id"] == run_id]
    assert (run["thread_id"], run["question"], run["route"], run["status"]) == (
        tid, "MCP cumulative_return(nav) on nav", "dsl", "SUCCEEDED",
    )
    detail = _ok(client.get(url, headers=headers))
    assert detail["answer"] == result["answer"]
    assert detail["verification_level"] == "verified_dsl"
    assert detail["manifest"]["run_id"] == run_id
    assert detail["outcome_kind"] == result["answer"]["status"] == "completed"
    trace = _ok(client.get(f"{url}/trace", headers=headers))["trace_records"][-1]
    assert (trace["event"], trace["status"]) == ("terminal", "completed")
    _ok(client.get(f"{url}/artifacts/manifest.json", headers=headers))
    evidence_url = f"{url}/row-evidence?artifact_id=table&row_key=A01"
    assert _ok(client.get(evidence_url, headers=headers))["values"]["cumulative_return"] == "0.1"

    replay = _ok(client.post(f"{url}/replay", headers=headers), 202)
    assert replay["parent_run_id"] == run_id
    assert _events(client, replay["run_id"], headers)[-1]["status"] == "SUCCEEDED"
    paths = [Path(record["path"]) for record in store.list_artifacts(run_id)]
    assert paths and all(path.is_file() for path in paths)
    _ok(client.delete(f"/api/sessions/{sid}/datasets/{dataset_id}", headers=headers))
    assert not store.list_artifacts(run_id)
    assert all(not path.exists() for path in paths)
    detail = _ok(client.get(url, headers=headers))
    assert detail["answer"] is None and detail["manifest"] is None
    for endpoint in (f"{url}/artifacts/manifest.json", f"{url}/table", evidence_url):
        _error(client.get(endpoint, headers=headers), 404, "NOT_FOUND")


@pytest.mark.parametrize("failure", ["synthesis", "commit", "after_commit"])
def test_mcp_publication_failure_rolls_back(mcp_api, backend, monkeypatch, failure):
    client, app, mcp = mcp_api
    _, store, _ = backend
    session, headers = _session(client)
    sid = session["session_id"]
    _ok(_upload(client, headers, _SINGLE_NAV, dataset_id="nav"), 201)
    staged = []
    committed = []
    synthesize = mcp_server.synthesize_answer
    publish = store.publish_run_artifacts

    def check_staging(bundle):
        run_id = bundle.manifest.run_id
        staged.append((
            bundle.published_dir, (bundle.published_dir / "manifest.json").is_file(),
            store.get_run_for_session(run_id, sid)["status"], store.list_artifacts(run_id),
        ))
        if failure == "synthesis":
            raise RuntimeError("private synthesis failure")
        return synthesize(bundle)

    def fail_commit(run_id, *args, **kwargs):
        if failure == "after_commit":
            publish(run_id, *args, **kwargs)
            committed.append((store.get_run_for_session(run_id, sid)["status"], bool(store.list_artifacts(run_id))))
        raise RuntimeError("private commit failure")

    monkeypatch.setattr(mcp_server, "synthesize_answer", check_staging)
    if failure != "synthesis":
        monkeypatch.setattr(store, "publish_run_artifacts", fail_commit)
    assert "private" not in _tool_error(mcp.metric(sid, "nav"), "INFRA_ERROR")
    (staged_dir, manifest_existed, staged_status, staged_artifacts), = staged
    assert manifest_existed and staged_status == "RUNNING" and staged_artifacts == []
    assert committed == ([("SUCCEEDED", True)] if failure == "after_commit" else [])
    assert not staged_dir.exists()
    assert not list(app.state.runtime.published_root.rglob("manifest.json"))
    state = _ok(client.get(f"/api/sessions/{sid}/state", headers=headers))
    run, = state["runs"]
    run_id = run["run_id"]
    assert store.get_run_for_session(run_id, sid)["status"] == "FAILED"
    assert store.list_artifacts(run_id) == []
    url = f"/api/runs/{run_id}"
    detail = _ok(client.get(url, headers=headers))
    assert detail["status"] == "FAILED"
    assert detail["manifest"] is None and detail["answer"] is None and detail["artifacts"] == []
    _error(client.get(f"{url}/artifacts/manifest.json", headers=headers), 404, "NOT_FOUND")
    trace = _ok(client.get(f"{url}/trace", headers=headers))["trace_records"][-1]
    assert (trace["event"], trace["status"]) == ("terminal", "failed")


def test_mcp_profile_leaves_event_loop_responsive(mcp_api, backend, monkeypatch):
    client, _, mcp = mcp_api
    _, _, executor = backend
    session, headers = _session(client)
    _ok(_upload(client, headers, _SINGLE_NAV, dataset_id="nav"), 201)
    run_container = executor.run_container

    def slow_profile(ticket, **kwargs):
        assert ticket["mode"] == "profile"
        executor.entered.set()
        assert executor.release.wait(5)
        return run_container(ticket, **kwargs)

    monkeypatch.setattr(executor, "run_container", slow_profile)
    with ThreadPoolExecutor(max_workers=2) as pool:
        profile = pool.submit(mcp.call, "profile_dataset", session_id=session["session_id"], dataset_id="nav")
        try:
            assert executor.entered.wait(5)
            start = time.monotonic()
            health = _ok(pool.submit(client.get, "/api/health").result(timeout=0.3))
            assert time.monotonic() - start < 0.3
            assert health["ready"] and health["slot_busy"] and not profile.done()
        finally:
            executor.release.set()
        assert _tool_json(profile.result(timeout=5))["profile"]["row_count"] == 2


@pytest.mark.parametrize("failure", ["uncertain_creation", "staging_cleanup"])
def test_mcp_cleanup_failure_interrupts_run_and_closes_admission(mcp_api, backend, monkeypatch, failure):
    client, app, mcp = mcp_api
    _, store, executor = backend
    session, headers = _session(client)
    sid = session["session_id"]
    _ok(_upload(client, headers, _SINGLE_NAV, dataset_id="nav"), 201)
    executor.admission_open = True
    run_container = executor.run_container

    def unclean_run(ticket, **kwargs):
        if ticket["mode"] != "dsl_run":
            return run_container(ticket, **kwargs)
        executor.admission_open = False
        if failure == "uncertain_creation":
            run_id = kwargs["run_id"]
            stage = executor.staging_root / run_id / "1"
            stage.mkdir(parents=True)
            store.start_run_attempt(run_id, session_id=sid, attempt=1, staging_dir=stage)
            raise SandboxInfraError("INFRA_ERROR", "Could not confirm container creation", container_triggered=True)
        result = run_container(ticket, **kwargs)
        assert result.cleanup_confirmed
        result.outputs.clear()
        result.error_code = "INFRA_ERROR"
        result.error_hint = "Run finalization failed: private staging path"
        return result

    monkeypatch.setattr(executor, "run_container", unclean_run)
    assert "private" not in _tool_error(mcp.metric(sid, "nav"), "INFRA_ERROR")
    run, = [run for run in store.list_runs_for_session(sid) if run["thread_id"] == session["thread_id"]]
    assert run["status"] == "INTERRUPTED"
    assert Path(run["staging_dir"]).is_dir()
    assert bool(run["container_id"]) is (failure == "staging_cleanup")
    assert not executor.admission_open and not app.state.runtime.ready
    health = _ok(client.get("/api/health"))
    assert health["ready"] is False and health["slot_busy"] is True
    _error(client.post("/api/runs", headers=headers, json={"question": "Retry the metric", "dataset_ids": ["nav"]}),
           503, "INFRA_ERROR")


def test_mcp_rejects_cli_only_session(mcp_api, backend, tmp_path):
    _, app, mcp = mcp_api
    _, store, executor = backend
    source = tmp_path / "nav.csv"
    source.write_bytes(_SINGLE_NAV)
    ingest_csv(source, store, app.state.inputs_root, session_id="local", dataset_id="nav")
    assert store.get_dataset_for_session("local", "nav") is not None
    assert store.get_session("local") is None
    _tool_error(mcp.call("profile_dataset", session_id="local", dataset_id="nav"), "NOT_FOUND")
    _tool_error(mcp.metric("local", "nav"), "NOT_FOUND")
    assert not executor.tickets


def test_mcp_invalid_filters_and_dates_return_structured_errors(mcp_api):
    client, _, mcp = mcp_api
    session, headers = _session(client)
    sid = session["session_id"]
    _ok(_upload(client, headers, _MULTI_NAV, dataset_id="nav"), 201)
    for missing, bad_filter in (
        ("column_id", {"operator": "eq", "value": "A01"}),
        ("operator", {"column_id": "asset_id", "value": "A01"}),
    ):
        message = _tool_error(mcp.metric(sid, "nav", filters=[bad_filter]), "INPUT_INVALID")
        assert missing in message and message != repr(missing)
    for invalid_date in ("not_a_column", "nav"):
        _tool_error(mcp.metric(sid, "nav", date_column=invalid_date), "INPUT_INVALID")
    _tool_error(mcp.metric(sid, "nav", filters=[
        {"column_id": "date", "operator": "eq", "value": "2025-02-30"},
    ]), "INPUT_INVALID")


def test_mcp_period_return_preserves_entity_and_date_keys(mcp_api):
    client, _, mcp = mcp_api
    session, headers = _session(client)
    _ok(_upload(client, headers, _MULTI_NAV, dataset_id="nav"), 201)
    result = _tool_json(mcp.metric(session["session_id"], "nav", metric_name="period_return"))
    asset_key, date_key = result["table"]["key_columns"]
    assert {
        (row[asset_key], row[date_key]): row["period_return"]
        for row in result["table"]["rows"] if row["period_return"] is not None
    } == {("A01", "2025-01-02"): "0.1", ("A02", "2025-01-04"): "0.2"}


def test_mcp_financial_row_metrics_preserve_company_key(mcp_api):
    client, _, mcp = mcp_api
    session, headers = _session(client)
    data = (
        b"company_id,profit,opening_equity,closing_equity,debt,total_assets\n"
        b"C01,10,100,100,20,200\n"
        b"C02,40,200,200,60,200\n"
    )
    _ok(_upload(client, headers, data, dataset_id="corporate"), 201)
    for metric, fields, expected in (
        ("roe", ["profit", "opening_equity", "closing_equity"], {"C01": "0.1", "C02": "0.2"}),
        ("debt_asset_ratio", ["debt", "total_assets"], {"C01": "0.1", "C02": "0.3"}),
        ("difference", ["total_assets", "debt"], {"C01": 180, "C02": 140}),
    ):
        result = _tool_json(mcp.metric(
            session["session_id"], "corporate", metric_name=metric, fields=fields, date_column=None,
        ))
        key, = result["table"]["key_columns"]
        assert {row[key]: row[metric] for row in result["table"]["rows"]} == expected


def test_mcp_metric_preserves_integer_groups_and_can_pin_one_asset(mcp_api):
    client, _, mcp = mcp_api
    session, headers = _session(client)
    sid = session["session_id"]
    _ok(_upload(client, headers, _MULTI_NAV, dataset_id="nav"), 201)
    grouped = _tool_json(mcp.metric(sid, "nav", group_by=["segment"]))
    key, = grouped["table"]["key_columns"]
    assert grouped["table"]["columns"][key]["type"] == "integer"
    assert {row[key]: row["cumulative_return"] for row in grouped["table"]["rows"]} == {101: "0.1", 202: "0.2"}
    pinned = _tool_json(mcp.metric(sid, "nav", filters=[{"column_id": "asset_id", "operator": "eq", "value": "A01"}]))
    assert pinned["table"] is None
    assert pinned["metrics"][0]["canonical_value"] == "0.1"


@pytest.mark.parametrize("dataset_id", ["s_metric", "s_filter"])
def test_mcp_step_ids_do_not_collide_with_dataset_ids(mcp_api, dataset_id):
    client, _, mcp = mcp_api
    session, headers = _session(client)
    _ok(_upload(client, headers, _SINGLE_NAV, dataset_id=dataset_id), 201)
    result = _tool_json(mcp.metric(
        session["session_id"], dataset_id, filters=[{"column_id": "date", "operator": "gte", "value": "2025-01-01"}],
    ))
    assert result["table"] is None
    assert result["metrics"][0]["canonical_value"] == "0.1"


def test_health_disables_mcp_discovery(backend):
    app_factory, _, _ = backend
    with TestClient(app_factory(enable_mcp=False)) as client:
        health = _ok(client.get("/api/health"))
        assert health["mcp_endpoint"] is None
        assert health["mcp_tools"] == []


def test_mcp_returns_structured_503_after_startup_cleanup_failure(backend, monkeypatch):
    app_factory, _, executor = backend

    def fail_cleanup(**kwargs):
        raise RuntimeError("private startup error")

    monkeypatch.setattr(executor, "startup_cleanup", fail_cleanup)
    with TestClient(app_factory()) as client:
        assert _ok(client.get("/api/health"))["ready"] is False
        response = client.post("/mcp")
        assert response.status_code == 503
        assert response.json() == {
            "code": "INFRA_ERROR", "message": "Interactive runtime or MCP server is unavailable",
        }
