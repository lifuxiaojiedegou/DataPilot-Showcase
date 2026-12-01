"""M4 Step 4 tests: standard MCP Server on FastAPI Streamable HTTP & shared execution slot (RFC §1 & §7)."""

from __future__ import annotations

import asyncio
import json
import runpy
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from agent_app.api.app import create_app
from agent_app.runtime_core.metrics import DSL_ENGINE_VERSION, list_financial_metrics
from agent_app.storage.db import RunStore
from test_m4_step2_api import IMAGE, LocalExecutor, REPO

_NAV_CSV = (
    "date,asset_id,company_id,nav,benchmark_close,risk_free_daily\n"
    "2025-01-02,A01,C01,1.00,100.0,0.0001\n"
    "2025-01-03,A01,C01,1.10,105.0,0.0001\n"
    "2025-01-06,A01,C01,0.99,102.0,0.0001\n"
    "2025-01-07,A01,C01,1.15,108.0,0.0001\n"
).encode("utf-8")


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
    if getattr(result, "structuredContent", None) is not None:
        return dict(result.structuredContent)
    texts = [item.text for item in result.content if getattr(item, "type", None) == "text"]
    assert texts, f"Missing text content in MCP tool result: {result}"
    return json.loads(texts[0])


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
            assert health["mcp_endpoint"] == "http://127.0.0.1:8000/mcp"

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
                                "filters": [{"column_id": "asset_id", "operator": "eq", "value": "A01"}],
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
                    assert unauth_profile.isError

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
                    assert unauth_metric.isError

                    bad_metric = await mcp_session.call_tool(
                        "run_dsl_metric",
                        {
                            "session_id": sid1,
                            "dataset_id": ds_id,
                            "metric_name": "magic_unregistered_ratio",
                            "fields": ["nav"],
                        },
                    )
                    assert bad_metric.isError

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
                    assert busy_mcp_profile.isError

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
                    assert busy_mcp_metric.isError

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
