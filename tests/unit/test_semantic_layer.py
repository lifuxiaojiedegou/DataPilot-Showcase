"""Unit tests for Stage 2B: Lightweight Semantic Layer (metric definitions & audit trail)."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

from fastapi.testclient import TestClient

from agent_app.api.app import create_app
from agent_app.api.scenarios import InteractiveDemoPlanner
from agent_app.budget import offline_model_metadata
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.llm.codegen import OpenAICompatibleCodegen
from agent_app.llm.config import LlmSettings
from agent_app.schemas import (
    AggregateItem,
    BasisCard,
    CodegenIn,
    Context,
    Dataset,
    Filter,
    Options,
    OutputSpec,
    PlanIn,
    PlanOut,
    PythonIntent,
    ResultField,
    Step,
)
from agent_app.semantic import (
    MetricDefinition,
    MetricDefinitionInput,
    build_semantic_excerpts,
    get_preset_pack,
    list_preset_packs,
    match_semantic_metrics,
    merge_rag_excerpts,
    metric_to_rag_excerpt,
    semantic_source_id,
)
from agent_app.storage.db import RunStore
from test_m4_step2_api import IMAGE, REPO, LocalExecutor

SAMPLE_CSV = (
    "order_date,channel,net_amount,cost_amount,is_refunded\n"
    "2026-03-01,抖音直播,500,320,false\n"
    "2026-03-05,天猫旗舰,800,400,false\n"
    "2026-03-10,抖音直播,200,130,true\n"
).encode("utf-8")


def _make_runtime(tmp_path: Path, monkeypatch, *, planner, **extra) -> InteractiveRuntime:
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)
    store = RunStore(tmp_path / "app.sqlite3")
    executor = LocalExecutor(store, tmp_path, entry)
    return InteractiveRuntime(
        store=store,
        executor=executor,
        image_id=IMAGE,
        planner=planner,
        checkpoint_db_path=tmp_path / "cp.sqlite3",
        published_root=tmp_path / "pub",
        logs_root=tmp_path / "logs",
        inputs_root=tmp_path / "inputs",
        **extra,
    )


def test_semantic_matcher_exact_alias_stem_and_broad_query():
    pack = get_preset_pack("ecommerce_retail")
    assert pack is not None
    metrics = pack.metrics

    # Exact Chinese name match
    hit1 = match_semantic_metrics("请计算各渠道毛利率和退款率", metrics)
    assert [m.metric_id for m in hit1[:2]] == ["biz.gross_margin", "biz.refund_rate"] or set(
        m.metric_id for m in hit1[:2]
    ) == {"biz.gross_margin", "biz.refund_rate"}

    # Alias + stem match ("退货" / "GM%")
    hit2 = match_semantic_metrics("看下各品类的 GM% 表现", metrics)
    assert hit2 and hit2[0].metric_id == "biz.gross_margin"

    # Broad investigation fallback only when enabled
    hit3_off = match_semantic_metrics("为什么抖音直播最近表现偏弱？", metrics, include_session_context_on_broad_query=False)
    assert hit3_off == []
    hit3_on = match_semantic_metrics("为什么抖音直播最近表现偏弱？", metrics, include_session_context_on_broad_query=True)
    assert len(hit3_on) == 4

    # Excerpt formatting fits <= 512 chars & semantic: prefix
    excerpts = build_semantic_excerpts("毛利率是多少", metrics)
    assert len(excerpts) == 1
    assert excerpts[0]["document_id"] == semantic_source_id("biz.gross_margin")
    assert len(excerpts[0]["text"]) <= 512

    merged = merge_rag_excerpts(
        excerpts,
        [excerpts[0], {"document_id": "finance.roe.v1", "text": "ROE rule"}],
        limit=8,
    )
    assert [item["document_id"] for item in merged] == ["semantic:biz.gross_margin", "finance.roe.v1"]


def test_semantic_metrics_storage_and_api_crud(tmp_path: Path, monkeypatch):
    runtime = _make_runtime(tmp_path, monkeypatch, planner=InteractiveDemoPlanner())
    app = create_app(runtime=runtime, enable_rag=False, enable_mcp=False)
    with TestClient(app) as client:
        presets_res = client.get("/api/semantic/presets")
        assert presets_res.status_code == 200
        assert len(presets_res.json()["presets"]) == len(list_preset_packs())

        s1 = client.post("/api/sessions", json={"title": "口径测试"}).json()
        sid1 = s1["session_id"]
        h1 = {"X-Session-Id": sid1}

        s2 = client.post("/api/sessions", json={"title": "他人会话"}).json()
        h2 = {"X-Session-Id": s2["session_id"]}

        # Upsert custom metric
        put_res = client.put(
            f"/api/sessions/{sid1}/metrics/biz.custom_margin",
            headers=h1,
            json={
                "name": "自定义毛利率",
                "aliases": ["净毛利率", "custom gm"],
                "formula": "(sum(net_amount) - sum(cost_amount)) / sum(net_amount)",
                "filters_hint": "is_refunded = false",
                "recommended_route": "python",
                "unit": "%",
                "notes": "仅统计未退款订单",
            },
        )
        assert put_res.status_code == 200
        assert put_res.json()["metric"]["metric_id"] == "biz.custom_margin"

        # Cross-session access denied
        assert client.get(f"/api/sessions/{sid1}/metrics", headers=h2).status_code in {403, 404}

        # State includes metrics
        state = client.get(f"/api/sessions/{sid1}/state", headers=h1).json()
        assert len(state["metrics"]) == 1
        assert state["metrics"][0]["name"] == "自定义毛利率"

        # Apply preset pack
        apply_res = client.post(f"/api/sessions/{sid1}/metrics/presets/ecommerce_retail", headers=h1)
        assert apply_res.status_code == 200
        assert apply_res.json()["applied_count"] == 5
        assert len(apply_res.json()["metrics"]) == 6

        # Delete custom metric
        del_res = client.delete(f"/api/sessions/{sid1}/metrics/biz.custom_margin", headers=h1)
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True
        assert client.delete(f"/api/sessions/{sid1}/metrics/biz.custom_margin", headers=h1).status_code == 404

        # Deleting session cleans up session_metrics cleanly
        assert client.delete(f"/api/sessions/{sid1}", headers=h1).status_code == 200


def test_semantic_layer_flows_into_planner_and_basis_card_without_leaking_to_clean_sessions(tmp_path: Path, monkeypatch):
    captured_contexts: list[list[dict[str, str]]] = []

    class _TurnContextPlanner:
        def model_metadata(self, stage):
            return offline_model_metadata(stage)

        def propose_plan(self, plan_in: PlanIn, *, retry_feedback=None, retry_index=0, turn_context=None):
            excerpts = [
                {"document_id": item.document_id, "text": item.text}
                for item in (getattr(turn_context, "rag_excerpts", None) or ())
            ]
            captured_contexts.append(excerpts)
            ds_id = plan_in.ctx.datasets[0].id
            return PlanOut(
                route="dsl",
                steps=[
                    Step(
                        id="s1",
                        op="filter",
                        inputs=[ds_id],
                        columns=[],
                        options=Options(filters=[Filter(column_id="c05", operator="eq", value=False)]),
                    ),
                    Step(
                        id="s2",
                        op="aggregate",
                        inputs=["s1"],
                        columns=[],
                        options=Options(
                            group_by=[],
                            aggregations=[
                                AggregateItem(
                                    output="net_sales",
                                    reducer="sum",
                                    column="c03",
                                    count_mode=None,
                                    filters=[],
                                    quantile=None,
                                ),
                            ],
                        ),
                    ),
                ],
                result=OutputSpec(
                    kind="scalar",
                    source="s2",
                    fields=[
                        ResultField(field="net_sales", source_field="net_sales", type="decimal", unit="CNY", nullable=False),
                    ],
                    key_columns=[],
                    order_by=[],
                    chart=None,
                ),
                boundary=None,
            )

    runtime = _make_runtime(tmp_path, monkeypatch, planner=_TurnContextPlanner())
    app = create_app(runtime=runtime, enable_rag=False, enable_mcp=False)
    with TestClient(app) as client:
        # 1) Clean session with NO semantic metrics -> rag_sources stays None (no leakage)
        clean_sid = client.post("/api/sessions", json={"title": "纯净会话"}).json()["session_id"]
        clean_h = {"X-Session-Id": clean_sid}
        ds_clean = client.post(
            f"/api/sessions/{clean_sid}/datasets",
            headers=clean_h,
            files={"file": ("sales.csv", SAMPLE_CSV, "text/csv")},
        ).json()
        r1 = client.post(
            "/api/runs",
            headers=clean_h,
            json={"question": "统计净销售额", "dataset_ids": [ds_clean["dataset_id"]], "rag_enabled": False},
        ).json()
        # Wait for worker
        runtime._active  # ensure runtime initialized
        detail1 = None
        for _ in range(50):
            detail1 = client.get(f"/api/runs/{r1['run_id']}", headers=clean_h).json()
            if detail1["status"] == "SUCCEEDED":
                break
        assert detail1 is not None and detail1["status"] == "SUCCEEDED"
        assert detail1["basis_card"].get("rag_sources") in (None, [])
        assert captured_contexts[-1] == []

        # 2) Configure session metric -> matched automatically even when rag_enabled=False
        runtime.upsert_session_metric(
            clean_sid,
            "biz.net_sales",
            MetricDefinitionInput(
                name="净销售额",
                aliases=["有效销售额"],
                formula="sum(net_amount) where is_refunded=false",
                filters_hint="is_refunded = false",
                recommended_route="dsl",
                unit="CNY",
            ),
        )
        r2 = client.post(
            "/api/runs",
            headers=clean_h,
            json={"question": "统计净销售额", "dataset_ids": [ds_clean["dataset_id"]], "rag_enabled": False},
        ).json()
        detail2 = None
        for _ in range(50):
            detail2 = client.get(f"/api/runs/{r2['run_id']}", headers=clean_h).json()
            if detail2["status"] == "SUCCEEDED":
                break
        assert detail2 is not None and detail2["status"] == "SUCCEEDED"
        assert detail2["basis_card"]["rag_sources"] == ["semantic:biz.net_sales"]
        assert captured_contexts[-1][0]["document_id"] == "semantic:biz.net_sales"


def test_semantic_layer_flows_into_phase2_investigator_and_codegen_payload(tmp_path: Path, monkeypatch):
    seen_inv_messages: list[list[dict]] = []

    def _proposer(messages: list[dict], call_index: int) -> dict:
        seen_inv_messages.append(messages)
        if len(seen_inv_messages) == 1:
            return {
                "action": "query",
                "title": "未退款净销售额",
                "rationale": "核对有效销售额基数",
                "plan": {
                    "route": "dsl",
                    "steps": [
                        {
                            "id": "s1",
                            "op": "filter",
                            "inputs": ["ds_sales"],
                            "columns": [],
                            "options": {"filters": [{"column_id": "c05", "operator": "eq", "value": False}]},
                        },
                        {
                            "id": "s2",
                            "op": "aggregate",
                            "inputs": ["s1"],
                            "columns": [],
                            "options": {
                                "group_by": [],
                                "aggregations": [
                                    {
                                        "output": "net_sales",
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
                        "kind": "scalar",
                        "source": "s2",
                        "fields": [
                            {
                                "field": "net_sales",
                                "source_field": "net_sales",
                                "type": "decimal",
                                "unit": "CNY",
                                "nullable": True,
                            }
                        ],
                        "key_columns": [],
                        "order_by": [],
                        "chart": None,
                    },
                    "boundary": None,
                },
            }
        return {
            "action": "conclude",
            "headline": "有效净销售额为 1300 CNY",
            "summary": "排除退款订单后，总有效净销售额为 1300 CNY。",
            "findings": [{"claim": "有效净销售额合计 1300 CNY。", "evidence_steps": [1]}],
            "caveats": [],
            "next_questions": [],
        }

    runtime = _make_runtime(tmp_path, monkeypatch, planner=InteractiveDemoPlanner(), investigation_proposer=_proposer)
    app = create_app(runtime=runtime, enable_rag=False, enable_mcp=False)
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"title": "归因语义测试"}).json()["session_id"]
        headers = {"X-Session-Id": sid}
        up = client.post(
            f"/api/sessions/{sid}/datasets",
            headers=headers,
            data={"dataset_id": "ds_sales"},
            files={"file": ("sales.csv", SAMPLE_CSV, "text/csv")},
        )
        assert up.status_code == 201, up.text
        assert client.post(f"/api/sessions/{sid}/metrics/presets/ecommerce_retail", headers=headers).status_code == 200
        res = client.post(
            "/api/runs",
            headers=headers,
            json={"question": "为什么抖音直播的毛利率和净销售额偏弱？", "dataset_ids": ["ds_sales"]},
        )
        assert res.status_code == 202, res.text
        run_id = res.json()["run_id"]
        detail = None
        for _ in range(100):
            detail = client.get(f"/api/runs/{run_id}", headers=headers).json()
            if detail["status"] in {"SUCCEEDED", "FAILED"}:
                break
        assert detail is not None and detail["status"] == "SUCCEEDED", detail
        inv = detail["investigation"]
        assert inv is not None
        assert "semantic:biz.gross_margin" in inv["rag_sources"]
        assert "semantic:biz.net_sales" in inv["rag_sources"]
        user_payload = json.loads(seen_inv_messages[0][-1]["content"])
        assert "business_definitions" in user_payload
        doc_ids = {item["document_id"] for item in user_payload["business_definitions"]}
        assert {"semantic:biz.gross_margin", "semantic:biz.net_sales"} <= doc_ids

    # Also verify CodegenIn passes business_definitions into OpenAICompatibleCodegen prompt
    settings = LlmSettings(enabled=True, api_key="test-key", base_url="http://127.0.0.1:9999/v1", model="test-model")
    codegen = OpenAICompatibleCodegen(client=object(), settings=settings)
    metric = MetricDefinition(
        metric_id="biz.gross_margin",
        name="毛利率",
        formula="(sum(net_amount) - sum(cost_amount)) / sum(net_amount)",
        unit="%",
    )
    excerpt = metric_to_rag_excerpt(metric)
    ds = Dataset(id="ds_sales", sha256="a" * 64, parser_profile_id="csv_utf8_v1", sheet=None)
    ctx = Context(run_id="run_cg", datasets=[ds], policy_id="m1", remaining_ms=10_000, plan_retry_count=0, heal_count=0)
    intent = PythonIntent(
        route="python",
        goal="计算毛利率",
        outside_dsl_reason="custom_ratio",
        approval_id="approval_1",
        result=OutputSpec(
            kind="scalar",
            source="ds_sales",
            fields=[ResultField(field="gm", source_field="gm", type="decimal", unit="%", nullable=False)],
            key_columns=[],
            order_by=[],
            chart=None,
        ),
        basis_card=BasisCard(filters=[], deduplication=None, alignment=None, denominator=None, annualization_k=None, warning_codes=[]),
        invariants=["finite_numbers"],
    )
    req_with_defs = CodegenIn(ctx=ctx, plan=intent, sdk_version="sandbox_py_v1", business_definitions=[excerpt])
    msgs_with = codegen._build_request_messages(req_with_defs)
    assert "business_definitions" in msgs_with[1]["content"]
    assert "semantic:biz.gross_margin" in msgs_with[1]["content"]

    req_without_defs = CodegenIn(ctx=ctx, plan=intent, sdk_version="sandbox_py_v1")
    msgs_without = codegen._build_request_messages(req_without_defs)
    assert "business_definitions" not in msgs_without[1]["content"]
