"""Unit tests for Stage 1 (P0): native OpenAI Tool Calling and hybrid Phase 2 investigation."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_app.api.app import create_app
from agent_app.interactive.investigator import run_investigation
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.llm.client import (
    LlmClientError,
    LlmCompatRetryError,
    OpenAICompatibleClient,
    ToolCall,
)
from agent_app.llm.config import LlmSettings
from agent_app.llm.planner import OpenAICompatiblePlanner
from agent_app.llm.tools import (
    build_investigator_tools,
    build_planner_tools,
    format_assistant_tool_call_message,
    format_tool_result_message,
    tool_call_to_investigator_action,
    tool_call_to_plan_payload,
)
from agent_app.planner.python_fixtures import ScriptedCodegenProvider
from agent_app.schemas import Candidate, Column, Context, Dataset, PlanIn, PlanOut, PythonIntent
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv
from test_m4_step2_api import IMAGE, REPO, LocalExecutor

API_KEY = "sk-test-tool-calling-secret-value"

MARGIN_CSV = (
    "order_date,channel,category,revenue_cny,cost_cny,is_refunded\n"
    "2026-03-01,抖音直播,美妆,1000,600,false\n"
    "2026-03-02,抖音直播,美妆,500,300,true\n"
    "2026-03-03,京东自营,家电,2000,1200,false\n"
    "2026-03-04,京东自营,家电,1000,600,false\n"
).encode("utf-8")


def _tool_response(name: str, args: dict, *, call_id: str = "call_1", cached_tokens: int = 128) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "deepseek-flash",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args, ensure_ascii=False),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 300,
                "completion_tokens": 80,
                "total_tokens": 380,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
        },
    )


def test_client_parses_tool_calls_and_cached_tokens():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return _tool_response("run_dsl_query", {"steps": [], "result": {}, "basis_card": {}}, cached_tokens=256)

    settings = LlmSettings(enabled=True, api_key=API_KEY, model="deepseek-flash")
    client = OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler))
    try:
        tools = build_planner_tools(allow_python=False)
        resp = client.chat(
            [{"role": "user", "content": "Sum revenue"}],
            tools=tools,
            tool_choice="required",
            parallel_tool_calls=False,
        )
    finally:
        client.close()

    assert len(captured) == 1
    assert captured[0]["tool_choice"] == "required"
    assert captured[0]["parallel_tool_calls"] is False
    assert "response_format" not in captured[0]
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "run_dsl_query"
    assert resp.usage.prompt_cache_hit_tokens == 256


def test_client_caches_unsupported_tools_and_falls_back_to_json_mode():
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "parallel_tool_calls" in body:
            return httpx.Response(400, json={"error": {"message": "Unknown parameter: parallel_tool_calls"}})
        if "tools" in body:
            return httpx.Response(400, json={"error": {"message": "tools are not supported by this model"}})
        return httpx.Response(
            200,
            json={
                "model": "legacy-model",
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    settings = LlmSettings(enabled=True, api_key=API_KEY, model="legacy-model", disable_thinking=False)
    client = OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler))
    try:
        tools = build_planner_tools()
        with pytest.raises(LlmCompatRetryError, match="parallel_tool_calls"):
            client.chat([{"role": "user", "content": "hi"}], json_mode=True, tools=tools, tool_choice="required", parallel_tool_calls=False)
        with pytest.raises(LlmCompatRetryError, match="tools"):
            client.chat([{"role": "user", "content": "hi"}], json_mode=True, tools=tools, tool_choice="required", parallel_tool_calls=False)
        resp = client.chat([{"role": "user", "content": "hi"}], json_mode=True, tools=tools, tool_choice="required", parallel_tool_calls=False)
    finally:
        client.close()

    assert len(seen_payloads) == 3
    assert "parallel_tool_calls" in seen_payloads[0]
    assert "parallel_tool_calls" not in seen_payloads[1] and "tools" in seen_payloads[1]
    assert "tools" not in seen_payloads[2] and seen_payloads[2]["response_format"] == {"type": "json_object"}
    assert resp.tool_calls == ()
    assert resp.json_object() == {"ok": True}


def test_tool_adapters_convert_planner_and_investigator_calls():
    dsl_call = ToolCall(
        id="c1",
        name="run_dsl_query",
        arguments_raw=json.dumps({"steps": [{"id": "s1"}], "result": {"kind": "scalar"}, "basis_card": {}}),
    )
    assert tool_call_to_plan_payload(dsl_call)["route"] == "dsl"

    py_call = ToolCall(
        id="c2",
        name="propose_python_analysis",
        arguments_raw=json.dumps({"goal": "margin", "result": {"kind": "table"}, "basis_card": {}}),
    )
    assert tool_call_to_plan_payload(py_call)["route"] == "python"

    refine_call = ToolCall(id="c3", name="refine_filter", arguments_raw='{"column_id":"c02"}')
    assert tool_call_to_plan_payload(refine_call) == {"route": "refine", "column_id": "c02"}

    # ask_clarification must strip disallowed keys (basis_card, decision.hint) and align options -> clarification_options
    clar_call = ToolCall(
        id="c3b",
        name="ask_clarification",
        arguments_raw=json.dumps(
            {
                "decision": {"status": "refused", "reason_code": "missing_field", "hint": "not allowed"},
                "basis_card": {"filters": []},
                "detail_ids": ["net_profit"],
                "options": [],
            }
        ),
    )
    assert tool_call_to_plan_payload(clar_call) == {
        "route": "decision",
        "decision": {"status": "refused", "reason_code": "missing_field"},
        "detail_ids": ["net_profit"],
    }

    # Tool schema hygiene: no union array types on boundary, no basis_card on ask_clarification
    planner_tools = {t["function"]["name"]: t["function"]["parameters"] for t in build_planner_tools(allow_python=False)}
    assert set(planner_tools) == {"run_dsl_query", "ask_clarification"}
    assert planner_tools["run_dsl_query"]["properties"]["boundary"]["type"] == "object"
    assert "basis_card" not in planner_tools["ask_clarification"]["properties"]
    assert planner_tools["ask_clarification"]["required"] == ["decision", "detail_ids"]

    inv_dsl = ToolCall(
        id="c4",
        name="run_dsl_step",
        arguments_raw=json.dumps({"title": "各渠道营收", "rationale": "看总量", "plan": {"route": "dsl", "steps": []}}),
    )
    act = tool_call_to_investigator_action(inv_dsl)
    assert act["action"] == "query" and act["_tool_call_id"] == "c4"

    inv_py = ToolCall(
        id="c5",
        name="run_python_step",
        arguments_raw=json.dumps({"title": "各渠道毛利率", "rationale": "算比率", "intent": {"route": "python"}}),
    )
    act_py = tool_call_to_investigator_action(inv_py)
    assert act_py["action"] == "python" and act_py["_tool_name"] == "run_python_step"

    inv_done = ToolCall(
        id="c6",
        name="conclude_investigation",
        arguments_raw=json.dumps({"headline": "结论", "summary": "总结", "findings": []}),
    )
    assert tool_call_to_investigator_action(inv_done)["action"] == "conclude"

    msg_a = format_assistant_tool_call_message("c4", "run_dsl_step", {"title": "t"})
    msg_t = format_tool_result_message("c4", '{"status":"completed"}')
    assert msg_a["role"] == "assistant" and msg_a["tool_calls"][0]["id"] == "c4"
    assert msg_t == {"role": "tool", "tool_call_id": "c4", "content": '{"status":"completed"}'}


def test_planner_accepts_native_tool_call_and_blocks_secret_leak():
    dsl_args = {
        "steps": [
            {
                "id": "s1",
                "op": "aggregate",
                "inputs": ["sales"],
                "columns": ["c04"],
                "options": {
                    "group_by": [],
                    "aggregations": [{"output": "total_rev", "reducer": "sum", "column": "c04"}],
                },
            },
        ],
        "result": {
            "kind": "scalar",
            "source": "s1",
            "fields": [{"field": "total_rev", "source_field": "total_rev", "type": "decimal", "unit": "CNY", "nullable": False}],
            "key_columns": [],
            "order_by": [],
            "chart": None,
        },
        "boundary": None,
    }

    seen_tools: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_tools.append([t["function"]["name"] for t in body.get("tools", [])])
        return _tool_response("run_dsl_query", dsl_args)

    settings = LlmSettings(enabled=True, api_key=API_KEY, model="deepseek-flash")
    client = OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler))
    planner = OpenAICompatiblePlanner(client, settings)
    plan_in = PlanIn(
        ctx=Context(
            run_id="r1",
            datasets=[Dataset(id="sales", sha256="a" * 64, sheet=None, parser_profile_id="csv_v1")],
            policy_id="m1",
            remaining_ms=30_000,
            plan_retry_count=0,
            heal_count=0,
        ),
        question="总销售额是多少？",
        available_columns=[
            Column(id="c04", dataset_id="sales", label="revenue_cny", kind="decimal", nullable=False, null_count=0, parse_errors=0),
        ],
        catalog_id="m1",
    )
    try:
        decision = planner.propose_plan(plan_in)
        assert isinstance(decision, PlanOut)
        assert decision.route == "dsl"
        assert decision.result.fields[0].field == "total_rev"
        assert seen_tools == [["run_dsl_query", "ask_clarification"]]
    finally:
        client.close()

    # Secret leakage inside tool_call arguments must be rejected
    def leaky_handler(_request: httpx.Request) -> httpx.Response:
        return _tool_response("run_dsl_query", {**dsl_args, "leaked": API_KEY})

    leaky_client = OpenAICompatibleClient(settings, transport=httpx.MockTransport(leaky_handler))
    leaky_planner = OpenAICompatiblePlanner(leaky_client, settings)
    try:
        with pytest.raises(LlmClientError, match="credentials"):
            leaky_planner.propose_plan(plan_in)
    finally:
        leaky_client.close()


def _python_margin_intent() -> dict:
    return {
        "route": "python",
        "goal": "Compute gross margin percentage by channel",
        "outside_dsl_reason": "derived_ratio_margin",
        "approval_id": "approval_inv_py",
        "result": {
            "kind": "table",
            "source": "margin_sales",
            "fields": [
                {"field": "channel", "source_field": "channel", "type": "string", "unit": None, "nullable": False},
                {"field": "margin_pct", "source_field": "margin_pct", "type": "number", "unit": "%", "nullable": False},
            ],
            "key_columns": ["channel"],
            "order_by": [],
            "chart": None,
        },
        "basis_card": {
            "filters": [],
            "deduplication": None,
            "alignment": None,
            "denominator": "sum(revenue_cny) per channel",
            "annualization_k": None,
            "warning_codes": [],
        },
        "invariants": ["finite_numbers", "non_negative"],
    }


_MARGIN_PYTHON_CODE = """
import csv, json
from decimal import Decimal
from pathlib import Path

def run(inputs_dir: Path, out_dir: Path, context: dict) -> None:
    by_ch = {}
    with (inputs_dir / "margin_sales.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ch = row["channel"]
            rev, cost = by_ch.get(ch, (Decimal(0), Decimal(0)))
            by_ch[ch] = (rev + Decimal(row["revenue_cny"]), cost + Decimal(row["cost_cny"]))
    rows = []
    for ch in sorted(by_ch):
        rev, cost = by_ch[ch]
        pct = float(((rev - cost) / rev) * Decimal(100))
        rows.append({"channel": ch, "margin_pct": round(pct, 2)})
    (out_dir / "table.json").write_text(json.dumps({
        "columns": {
            "channel": {"type": "string"},
            "margin_pct": {"type": "number", "unit": "%"},
        },
        "key_columns": ["channel"],
        "units": {"margin_pct": "%"},
        "total_rows": len(rows),
        "truncated": False,
        "rows": rows,
    }, ensure_ascii=False), encoding="utf-8")
    (out_dir / "result.json").write_text(json.dumps({
        "output": {
            "kind": "table",
            "status": "ok",
            "total_rows": len(rows),
            "truncated": False,
        },
    }), encoding="utf-8")
"""


def _dsl_channel_revenue_plan() -> dict:
    return {
        "route": "dsl",
        "steps": [
            {
                "id": "s1",
                "op": "aggregate",
                "inputs": ["margin_sales"],
                "columns": ["c02", "c04"],
                "options": {
                    "group_by": ["c02"],
                    "aggregations": [{"output": "rev_sum", "reducer": "sum", "column": "c04"}],
                },
            },
        ],
        "result": {
            "kind": "table",
            "source": "s1",
            "fields": [
                {"field": "channel", "source_field": "c02", "type": "string", "unit": None, "nullable": False},
                {"field": "rev_sum", "source_field": "rev_sum", "type": "integer", "unit": "CNY", "nullable": False},
            ],
            "key_columns": ["channel"],
            "order_by": [],
            "chart": None,
        },
        "boundary": None,
    }


def test_phase2_investigator_blocks_unauthorized_python_step_with_zero_containers(tmp_path: Path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    store.create_or_get_session("sess_hitl", title="HITL Investigation")
    csv_path = tmp_path / "margin_sales.csv"
    csv_path.write_bytes(MARGIN_CSV)
    record = ingest_csv(csv_path, store, tmp_path / "inputs", session_id="sess_hitl", dataset_id="margin_sales")
    executor = LocalExecutor(store, tmp_path, entry)

    # Pre-cache profile so we verify 0 Python containers run when unauthorized
    def handler(_request: httpx.Request) -> httpx.Response:
        return _tool_response(
            "run_python_step",
            {"title": "各渠道毛利率", "rationale": "计算毛利率", "intent": _python_margin_intent()},
            call_id="call_py_1",
        )

    settings = LlmSettings(enabled=True, api_key=API_KEY, model="deepseek-flash")
    client = OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler))
    codegen = ScriptedCodegenProvider(Candidate(python=_MARGIN_PYTHON_CODE))
    try:
        outcome = run_investigation(
            executor=executor,
            store=store,
            image_id=IMAGE,
            session_id="sess_hitl",
            run_id="run_inv_hitl",
            question="为什么抖音直播利润低？",
            dataset_records=[record],
            published_root=tmp_path / "published",
            inputs_root=tmp_path / "inputs",
            llm_client=client,
            llm_settings=settings,
            codegen_provider=codegen,
            authorized_python_approvals=frozenset(),
        )
    finally:
        client.close()

    assert outcome.report is None
    assert outcome.failure is not None
    assert outcome.failure.code == "POLICY_DENIED"
    assert "approval" in outcome.failure.hint.lower()
    assert outcome.python_run_count == 0
    assert outcome.dsl_run_count == 0


def test_phase2_hybrid_dsl_and_python_investigation_via_native_tool_calls(tmp_path: Path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    store.create_or_get_session("sess_hyb", title="Hybrid Investigation")
    csv_path = tmp_path / "margin_sales.csv"
    csv_path.write_bytes(MARGIN_CSV)
    record = ingest_csv(csv_path, store, tmp_path / "inputs", session_id="sess_hyb", dataset_id="margin_sales")
    executor = LocalExecutor(store, tmp_path, entry)

    seen_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        idx = len(seen_requests)
        if idx == 1:
            return _tool_response(
                "run_dsl_step",
                {"title": "各渠道销售额对比", "rationale": "先看各渠道总营收", "plan": _dsl_channel_revenue_plan()},
                call_id="call_dsl_1",
            )
        if idx == 2:
            return _tool_response(
                "run_python_step",
                {"title": "各渠道毛利率对比", "rationale": "用沙箱Python算毛利率", "intent": _python_margin_intent()},
                call_id="call_py_2",
            )
        return _tool_response(
            "conclude_investigation",
            {
                "headline": "京东自营销售额3000元领先，两渠道毛利率均为40%",
                "summary": "京东自营总销售额3000元高于抖音直播的1500元，两渠道毛利率均为40%。",
                "findings": [
                    {"claim": "京东自营总销售额达3000元，抖音直播为1500元。", "evidence_steps": [1]},
                    {"claim": "京东自营与抖音直播毛利率均为40%。", "evidence_steps": [2]},
                ],
                "caveats": [],
                "next_questions": ["按 category 汇总 revenue_cny"],
            },
            call_id="call_done_3",
        )

    settings = LlmSettings(enabled=True, api_key=API_KEY, model="deepseek-flash")
    client = OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler))
    codegen = ScriptedCodegenProvider(Candidate(python=_MARGIN_PYTHON_CODE))
    try:
        outcome = run_investigation(
            executor=executor,
            store=store,
            image_id=IMAGE,
            session_id="sess_hyb",
            run_id="run_inv_hybrid",
            question="为什么京东自营比抖音直播更赚钱？",
            dataset_records=[record],
            published_root=tmp_path / "published",
            inputs_root=tmp_path / "inputs",
            llm_client=client,
            llm_settings=settings,
            codegen_provider=codegen,
            authorized_python_approvals=frozenset({"approval_inv_py"}),
        )
    finally:
        client.close()

    assert outcome.failure is None
    assert outcome.report is not None
    assert outcome.dsl_run_count == 1
    assert outcome.python_run_count == 1
    assert outcome.report.verification_level == "sandbox_audited"
    assert [s.route for s in outcome.report.steps] == ["dsl", "python"]
    assert [s.verification_level for s in outcome.report.steps] == ["verified_dsl", "sandbox_audited"]

    # Verify OpenAI-standard multi-turn tool transcript was sent on turn 2 & turn 3
    turn3_roles = [m["role"] for m in seen_requests[2]["messages"]]
    assert "tool" in turn3_roles
    tool_ids = [m["tool_call_id"] for m in seen_requests[2]["messages"] if m["role"] == "tool"]
    assert tool_ids == ["call_dsl_1", "call_py_2"]
