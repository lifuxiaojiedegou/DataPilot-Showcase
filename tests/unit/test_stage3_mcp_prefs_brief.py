"""Unit tests for Stage 3: Audited Brief Export, Cross-Session Preference Memory, and Extended Agent MCP."""

from __future__ import annotations

import asyncio
import json
import runpy
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from agent_app.api import mcp_stdio
from agent_app.api.app import create_app
from agent_app.api.scenarios import InteractiveDemoPlanner
from agent_app.budget import offline_model_metadata
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.schemas import (
    AggregateItem,
    DateTrunc,
    Filter,
    Options,
    OutputSpec,
    PlanIn,
    PlanOut,
    ResultField,
    SortKey,
    Step,
)
from agent_app.semantic import WorkspacePreferences, preferences_to_prompt_dict
from agent_app.storage.db import RunStore
from test_m4_step2_api import IMAGE, REPO, LocalExecutor
from test_m4_step4_mcp import _LiveUvicornServer, _free_loopback_port, _tool_error, _tool_json

def _wait_run_succeeded(client: TestClient, run_id: str, headers: dict[str, str]) -> dict:
    ev = client.get(f"/api/runs/{run_id}/events", headers=headers)
    assert ev.status_code == 200, ev.text
    resp = client.get(f"/api/runs/{run_id}", headers=headers)
    assert resp.status_code == 200, resp.text
    detail = resp.json()
    assert detail["status"] == "SUCCEEDED", detail
    return detail


SALES_CSV = (
    "order_date,channel,net_amount,is_refunded\n"
    "2026-01-10,华东,500,false\n"
    "2026-02-15,华南,800,false\n"
    "2026-02-20,华东,200,true\n"
).encode("utf-8")


def _make_runtime(tmp_path: Path, monkeypatch, *, planner=None, **extra) -> InteractiveRuntime:
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)
    store = RunStore(tmp_path / "app.sqlite3")
    executor = LocalExecutor(store, tmp_path, entry)
    return InteractiveRuntime(
        store=store,
        executor=executor,
        image_id=IMAGE,
        planner=planner or InteractiveDemoPlanner(),
        checkpoint_db_path=tmp_path / "cp.sqlite3",
        published_root=tmp_path / "pub",
        logs_root=tmp_path / "logs",
        inputs_root=tmp_path / "inputs",
        **extra,
    )


def test_workspace_preferences_defaults_and_cross_session_injection(tmp_path: Path, monkeypatch):
    # Default preferences produce None (0 prompt overhead)
    assert preferences_to_prompt_dict(WorkspacePreferences()) is None

    seen_planner_prefs: list[dict | None] = []
    seen_inv_messages: list[list[dict]] = []

    class _PrefPlanner:
        def model_metadata(self, stage):
            return offline_model_metadata(stage)

        def propose_plan(self, plan_in: PlanIn, *, retry_feedback=None, retry_index=0, turn_context=None):
            seen_planner_prefs.append(getattr(turn_context, "user_preferences", None))
            ds_id = plan_in.ctx.datasets[0].id
            return PlanOut(
                route="dsl",
                steps=[
                    Step(
                        id="s1",
                        op="filter",
                        inputs=[ds_id],
                        columns=[],
                        options=Options(filters=[Filter(column_id="c04", operator="eq", value=False)]),
                    ),
                    Step(
                        id="s2",
                        op="aggregate",
                        inputs=["s1"],
                        columns=[],
                        options=Options(
                            group_by=["c02"],
                            aggregations=[
                                AggregateItem(
                                    output="rev",
                                    reducer="sum",
                                    column="c03",
                                    count_mode=None,
                                    filters=[],
                                    quantile=None,
                                )
                            ],
                        ),
                    ),
                ],
                result=OutputSpec(
                    kind="table",
                    source="s2",
                    fields=[
                        ResultField(field="channel", source_field="c02", type="string", unit=None, nullable=False),
                        ResultField(field="rev", source_field="rev", type="decimal", unit="CNY", nullable=True),
                    ],
                    key_columns=["channel"],
                    order_by=[SortKey(column_id="rev", direction="desc")],
                    chart=None,
                ),
                boundary=None,
            )

    def _proposer(messages: list[dict], _call_index: int) -> dict:
        seen_inv_messages.append(messages)
        if len(seen_inv_messages) == 1:
            return {
                "action": "query",
                "title": "按月汇总净销售额",
                "rationale": "查看月度趋势",
                "plan": {
                    "route": "dsl",
                    "steps": [
                        {
                            "id": "s1",
                            "op": "date_trunc",
                            "inputs": ["sales"],
                            "columns": [],
                            "options": {"date_trunc": {"column_id": "c01", "unit": "month", "output": "m"}},
                        },
                        {
                            "id": "s2",
                            "op": "aggregate",
                            "inputs": ["s1"],
                            "columns": [],
                            "options": {
                                "group_by": ["m"],
                                "aggregations": [
                                    {
                                        "output": "rev",
                                        "reducer": "sum",
                                        "column": "c03",
                                        "count_mode": None,
                                        "filters": [],
                                        "quantile": None,
                                    }
                                ],
                            },
                        },
                    ],
                    "result": {
                        "kind": "table",
                        "source": "s2",
                        "fields": [
                            {"field": "m", "source_field": "m", "type": "string", "unit": None, "nullable": True},
                            {"field": "rev", "source_field": "rev", "type": "decimal", "unit": "CNY", "nullable": True},
                        ],
                        "key_columns": ["m"],
                        "order_by": [{"column_id": "m", "direction": "asc"}],
                        "chart": None,
                    },
                    "boundary": None,
                },
            }
        return {
            "action": "conclude",
            "headline": "2月销售额高于1月",
            "summary": "2026-02 销售额达到 1000 CNY，高于 2026-01 的 500 CNY。",
            "findings": [{"claim": "2026-01 为 500 CNY，2026-02 为 1000 CNY。", "evidence_steps": [1]}],
            "caveats": [],
            "next_questions": [],
        }

    runtime = _make_runtime(tmp_path, monkeypatch, planner=_PrefPlanner(), investigation_proposer=_proposer)
    app = create_app(runtime=runtime, enable_rag=False, enable_mcp=False)
    with TestClient(app) as client:
        # Update cross-session preferences
        put_res = client.put(
            "/api/preferences",
            json={
                "default_unit_scale": "wan",
                "preferred_date_grain": "month",
                "default_exclude_refunded": True,
                "custom_notes": ["优先按月展示趋势", "突出异常渠道"],
            },
        )
        assert put_res.status_code == 200
        assert client.get("/api/preferences").json()["preferences"]["preferred_date_grain"] == "month"

        # Session A: single-turn run receives user_preferences and exports MD/HTML brief
        s1 = client.post("/api/sessions", json={"title": "Session A"}).json()
        sid1 = s1["session_id"]
        h1 = {"X-Session-Id": sid1}
        up = client.post(
            f"/api/sessions/{sid1}/datasets",
            headers=h1,
            data={"dataset_id": "sales"},
            files={"file": ("sales.csv", SALES_CSV, "text/csv")},
        )
        assert up.status_code == 201
        r1_resp = client.post(
            "/api/runs",
            headers=h1,
            json={"question": "按渠道统计销售额 <script>alert(1)</script>", "dataset_ids": ["sales"]},
        )
        assert r1_resp.status_code == 202, r1_resp.text
        r1 = r1_resp.json()
        _wait_run_succeeded(client, r1["run_id"], h1)
        assert seen_planner_prefs[-1] == {
            "preferred_date_grain": "month",
            "default_exclude_refunded": True,
            "notes": ["优先按月展示趋势", "突出异常渠道"],
        }

        # Export Markdown & HTML brief for single-turn run
        md_res = client.get(f"/api/runs/{r1['run_id']}/brief?format=markdown", headers=h1)
        assert md_res.status_code == 200
        assert "已验核 DSL" in md_res.text
        assert "华南" in md_res.text and "800" in md_res.text
        assert "计划 SHA-256" in md_res.text

        html_res = client.get(f"/api/runs/{r1['run_id']}/brief?format=html", headers=h1)
        assert html_res.status_code == 200
        assert "<script>alert(1)</script>" not in html_res.text
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_res.text
        assert "http://" not in html_res.text and "https://" not in html_res.text

        # Session B (brand new session!): inherits same workspace preferences in Phase 2 investigation
        s2 = client.post("/api/sessions", json={"title": "Session B"}).json()
        sid2 = s2["session_id"]
        h2 = {"X-Session-Id": sid2}
        # Cross-session brief access blocked
        assert client.get(f"/api/runs/{r1['run_id']}/brief?format=markdown", headers=h2).status_code in {403, 404}

        assert client.post(
            f"/api/sessions/{sid2}/datasets",
            headers=h2,
            data={"dataset_id": "sales"},
            files={"file": ("sales.csv", SALES_CSV, "text/csv")},
        ).status_code == 201
        r2_resp = client.post(
            "/api/runs",
            headers=h2,
            json={"question": "为什么2月销售额比1月高？", "dataset_ids": ["sales"]},
        )
        assert r2_resp.status_code == 202, r2_resp.text
        r2 = r2_resp.json()
        _wait_run_succeeded(client, r2["run_id"], h2)
        inv_payload = json.loads(seen_inv_messages[0][-1]["content"])
        assert inv_payload["user_preferences"]["preferred_date_grain"] == "month"

        # Investigation brief export (Markdown + HTML)
        inv_md = client.get(f"/api/runs/{r2['run_id']}/brief?format=markdown", headers=h2)
        assert inv_md.status_code == 200
        assert "关键归因发现" in inv_md.text
        assert "2026-02" in inv_md.text
        inv_html = client.get(f"/api/runs/{r2['run_id']}/brief?format=html", headers=h2)
        assert inv_html.status_code == 200
        assert "<!DOCTYPE html>" in inv_html.text


def test_extended_agent_mcp_tools_over_streamable_http_and_stdio_import(tmp_path: Path, monkeypatch):
    assert callable(mcp_stdio.run_stdio_server)
    runtime = _make_runtime(tmp_path, monkeypatch)
    app = create_app(runtime=runtime, enable_rag=False, enable_mcp=True, enable_extended_mcp=True)
    port = _free_loopback_port()

    async def _exercise(base_url: str) -> None:
        async with httpx.AsyncClient(base_url=base_url, timeout=15.0, trust_env=False) as web, httpx.AsyncClient(
            timeout=15.0, trust_env=False,
        ) as mcp_http:
            s1 = (await web.post("/api/sessions", json={"title": "MCP Agent Owner"})).json()
            s2 = (await web.post("/api/sessions", json={"title": "MCP Other"})).json()
            sid1, sid2 = s1["session_id"], s2["session_id"]

            up = await web.post(
                f"/api/sessions/{sid1}/datasets",
                headers={"X-Session-Id": sid1},
                data={"dataset_id": "sales"},
                files={"file": ("sales.csv", SALES_CSV, "text/csv")},
            )
            assert up.status_code == 201
            assert (
                await web.post(
                    f"/api/sessions/{sid1}/metrics/presets/ecommerce_retail",
                    headers={"X-Session-Id": sid1},
                )
            ).status_code == 200

            # 1. Default /mcp keeps exact 3 RFC §7 tools
            async with streamable_http_client(f"{base_url}/mcp", http_client=mcp_http) as (rs, ws, _):
                async with ClientSession(rs, ws) as base_mcp:
                    await base_mcp.initialize()
                    base_names = {t.name for t in (await base_mcp.list_tools()).tools}
                    assert base_names == {"profile_dataset", "run_dsl_metric", "list_financial_metrics"}

            # 2. Extended /mcp/agent exposes all 7 tools
            async with streamable_http_client(f"{base_url}/mcp/agent", http_client=mcp_http) as (rs, ws, _):
                async with ClientSession(rs, ws) as agent_mcp:
                    await agent_mcp.initialize()
                    names = {t.name for t in (await agent_mcp.list_tools()).tools}
                    assert names == {
                        "profile_dataset",
                        "run_dsl_metric",
                        "list_financial_metrics",
                        "list_session_metrics",
                        "run_verified_dsl",
                        "investigate_question",
                        "export_run_brief",
                    }

                    # list_session_metrics returns semantic metrics + preferences
                    m_res = _tool_json(await agent_mcp.call_tool("list_session_metrics", {"session_id": sid1}))
                    assert len(m_res["metrics"]) == 5
                    assert "preferences" in m_res

                    # run_verified_dsl executes a date_trunc + aggregate plan inside sandbox
                    plan = PlanOut(
                        route="dsl",
                        steps=[
                            Step(
                                id="s1",
                                op="date_trunc",
                                inputs=["sales"],
                                columns=[],
                                options=Options(date_trunc=DateTrunc(column_id="c01", unit="month", output="month")),
                            ),
                            Step(
                                id="s2",
                                op="aggregate",
                                inputs=["s1"],
                                columns=[],
                                options=Options(
                                    group_by=["month"],
                                    aggregations=[
                                        AggregateItem(
                                            output="rev",
                                            reducer="sum",
                                            column="c03",
                                            count_mode=None,
                                            filters=[],
                                            quantile=None,
                                        )
                                    ],
                                ),
                            ),
                        ],
                        result=OutputSpec(
                            kind="table",
                            source="s2",
                            fields=[
                                ResultField(field="month", source_field="month", type="string", unit=None, nullable=True),
                                ResultField(field="rev", source_field="rev", type="decimal", unit="CNY", nullable=True),
                            ],
                            key_columns=["month"],
                            order_by=[SortKey(column_id="month", direction="asc")],
                            chart=None,
                        ),
                        boundary=None,
                    ).model_dump(mode="json")
                    dsl_res = _tool_json(
                        await agent_mcp.call_tool(
                            "run_verified_dsl",
                            {"session_id": sid1, "plan": plan, "question": "按月汇总销售额"},
                        )
                    )
                    assert dsl_res["verification_level"] == "verified_dsl"
                    assert dsl_res["table"]["rows"] == [
                        {"month": "2026-01", "rev": "500"},
                        {"month": "2026-02", "rev": "1000"},
                    ]

                    # export_run_brief returns Markdown for owner and denies intruder
                    brief_res = _tool_json(
                        await agent_mcp.call_tool(
                            "export_run_brief",
                            {"session_id": sid1, "run_id": dsl_res["run_id"], "format": "markdown"},
                        )
                    )
                    assert "2026-02" in brief_res["content"]
                    _tool_error(
                        await agent_mcp.call_tool(
                            "export_run_brief",
                            {"session_id": sid2, "run_id": dsl_res["run_id"], "format": "markdown"},
                        ),
                        "POLICY_DENIED",
                    )

    with _LiveUvicornServer(app, port) as server:
        asyncio.run(_exercise(server.base_url))
