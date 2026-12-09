"""Unit tests for Phase 2 multi-step agentic investigation loop."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_app.api.app import create_app
from agent_app.interactive.investigator import (
    _ground_conclusion,
    _validate_step_filter_consistency,
    is_investigation_question,
)
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.interactive.schemas import InvestigationStepResult
from agent_app.schemas import PlanOut, ProfileOut
from agent_app.storage.db import RunStore
from test_m4_step2_api import IMAGE, REPO, LocalExecutor

SALES_CSV = (
    "order_date,category,region,amount_cny,is_refunded\n"
    "2026-02-10,食品,华东,200,false\n"
    "2026-02-20,数码,华南,300,false\n"
    "2026-03-05,食品,华东,500,false\n"
    "2026-03-18,家居,华东,700,false\n"
    "2026-03-31,家居,华南,900,false\n"
).encode("utf-8")


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("为什么 3 月销售额比 2 月高这么多？", True),
        ("帮我深度分析一下销售额波动的原因", True),
        ("全面诊断一下这张表的销售表现", True),
        ("Why did March revenue jump compared to February?", True),
        ("预测一下 2026 年 4 月的销售额", False),
        ("你好", False),
        ("那只看华东呢？", False),
        ("只看华东和华南呢？", False),
        ("按品类汇总销售额，退款订单排除", False),
    ],
)
def test_is_investigation_question_routing(question: str, expected: bool):
    assert is_investigation_question(question) is expected


def test_ground_conclusion_rejects_hallucinated_numbers():
    steps = [
        InvestigationStepResult(
            step_index=1,
            title="2月销售额汇总",
            rationale="确认2月基数",
            status="completed",
            basis_text='筛选：order_date ≥ "2026-02-01"，order_date ≤ "2026-02-28"；分组：全表汇总',
            output_kind="scalar",
            metrics=[{"name": "total_sales", "value": 500, "unit": "CNY", "row_count": 2}],
            row_count=2,
            elapsed_ms=50,
        ),
        InvestigationStepResult(
            step_index=2,
            title="3月销售额汇总",
            rationale="确认3月规模",
            status="completed",
            basis_text='筛选：order_date ≥ "2026-03-01"，order_date ≤ "2026-03-31"；分组：全表汇总',
            output_kind="scalar",
            metrics=[{"name": "total_sales", "value": 2100, "unit": "CNY", "row_count": 3}],
            row_count=3,
            elapsed_ms=55,
        ),
    ]
    hallucinated_draft = {
        "action": "conclude",
        "headline": "3月销售额飙升 99999 CNY",
        "summary": "2月为 500 CNY，3月暴涨了 99999 CNY。",
        "findings": [
            {"claim": "2月销售额为 500 CNY，3月销售额为 2100 CNY。", "evidence_steps": [1, 2]},
            {"claim": "虚构增长率 888%。", "evidence_steps": [2]},
        ],
        "caveats": ["数据仅覆盖 2 月和 3 月。"],
        "next_questions": ["按品类拆分 3 月销售额"],
    }
    report = _ground_conclusion(
        "为什么 3 月销售额比 2 月高？",
        hallucinated_draft,
        steps,
        model_alias="mock-model",
        total_elapsed_ms=120,
    )
    assert report.grounded is True
    assert "99999" not in report.headline
    assert "99999" not in report.summary
    assert all("888" not in f.claim for f in report.findings)
    assert any("500" in f.claim and "2100" in f.claim for f in report.findings)
    assert report.next_questions == ["按品类拆分 3 月销售额"]


def test_ground_conclusion_accepts_natural_prose_with_host_computed_comparisons():
    steps = [
        InvestigationStepResult(
            step_index=1,
            title="2月总销售额与订单数",
            rationale="建立2月基线",
            status="completed",
            basis_text='筛选：order_date ≥ "2026-02-01"，order_date ≤ "2026-02-28"；分组：全表汇总',
            output_kind="scalar",
            metrics=[
                {"name": "amount_sum", "value": 500, "unit": "CNY", "row_count": 2},
                {"name": "order_cnt", "value": 2, "unit": None, "row_count": 2},
            ],
            row_count=2,
            elapsed_ms=50,
        ),
        InvestigationStepResult(
            step_index=2,
            title="3月总销售额与订单数",
            rationale="确认3月规模",
            status="completed",
            basis_text='筛选：order_date ≥ "2026-03-01"，order_date ≤ "2026-03-31"；分组：全表汇总',
            output_kind="scalar",
            metrics=[
                {"name": "amount_sum", "value": 3950, "unit": "CNY", "row_count": 7},
                {"name": "order_cnt", "value": 7, "unit": None, "row_count": 7},
            ],
            row_count=7,
            elapsed_ms=55,
        ),
        InvestigationStepResult(
            step_index=3,
            title="3月按品类销售额拆分",
            rationale="定位核心驱动品类",
            status="completed",
            basis_text='筛选：order_date ≥ "2026-03-01"，order_date ≤ "2026-03-31"；分组：category',
            output_kind="table",
            table_columns=["category", "amount_sum", "order_cnt"],
            table_units={"amount_sum": "CNY"},
            table_rows=[
                {"category": "食品", "amount_sum": 1750, "order_cnt": 4},
                {"category": "家居", "amount_sum": 1600, "order_cnt": 2},
                {"category": "数码", "amount_sum": 600, "order_cnt": 1},
            ],
            row_count=3,
            elapsed_ms=60,
        ),
    ]
    natural_draft = {
        "action": "conclude",
        "headline": "3月销售额暴增 690%，由订单放量及食品、家居双轮驱动",
        "summary": (
            "3月总销售额达到 3,950 元，较2月的 500 元净增 3,450 元（约为 7.9 倍）。"
            "主要原因是订单数从 2 笔跃升至 7 笔，且3月食品（1,750 元，占 44.3%）与家居（1,600 元，占 40.5%）合计贡献了 84.8% 的营收。"
        ),
        "findings": [
            {"claim": "整体规模大幅跃升：3月销售额 3,950 元、订单 7 笔，较2月（500 元、2 笔）分别增长 690.0% 与 250.0%。", "evidence_steps": [1, 2]},
            {"claim": "品类结构集中拉动：3月食品贡献 1,750 元（44.3%），家居贡献 1,600 元（40.5%），数码为 600 元（15.2%）。", "evidence_steps": [3]},
        ],
        "caveats": ["2月仅 2 笔订单，未单独做品类拆分。"],
        "next_questions": ["按区域拆解3月销售额"],
    }
    report = _ground_conclusion(
        "为什么 3 月销售额比 2 月高这么多？",
        natural_draft,
        steps,
        model_alias="deepseek-flash",
        total_elapsed_ms=165,
    )
    assert report.grounded is True
    assert report.headline == natural_draft["headline"]
    assert report.summary == natural_draft["summary"]
    assert len(report.findings) == 2
    assert report.findings[0].claim == natural_draft["findings"][0]["claim"]
    assert report.findings[1].claim == natural_draft["findings"][1]["claim"]
    assert report.caveats == natural_draft["caveats"]


def test_validate_step_filter_consistency_catches_missing_or_dead_month_filter():
    profile = ProfileOut.model_validate({
        "profile_id": "prof_1",
        "dataset_id": "sales",
        "row_count": 10,
        "issue_codes": [],
        "columns": [
            {"id": "c01", "dataset_id": "sales", "label": "order_date", "kind": "date", "nullable": False, "null_count": 0, "parse_errors": 0},
            {"id": "c04", "dataset_id": "sales", "label": "amount_cny", "kind": "integer", "nullable": False, "null_count": 0, "parse_errors": 0},
        ],
    })
    unfiltered = PlanOut.model_validate({
        "route": "dsl",
        "steps": [
            {
                "id": "agg", "op": "aggregate", "inputs": ["sales"], "columns": ["c04"],
                "options": {"group_by": [], "aggregations": [{"output": "amount_sum", "reducer": "sum", "column": "c04", "count_mode": None, "filters": [], "quantile": None}]},
            },
        ],
        "result": {
            "kind": "scalar", "source": "agg",
            "fields": [{"field": "amount_sum", "source_field": "amount_sum", "type": "integer", "unit": "CNY", "nullable": True}],
            "key_columns": [], "order_by": [], "chart": None,
        },
        "boundary": None,
    })
    err = _validate_step_filter_consistency("2月销售额与订单数", unfiltered, {"sales": profile})
    assert err is not None and "NO reachable date filter" in err

    dead_filter = PlanOut.model_validate({
        "route": "dsl",
        "steps": [
            {
                "id": "f_feb", "op": "filter", "inputs": ["sales"], "columns": ["c01", "c04"],
                "options": {"filters": [
                    {"column_id": "c01", "operator": "gte", "value": "2026-02-01"},
                    {"column_id": "c01", "operator": "lte", "value": "2026-02-28"},
                ]},
            },
            {
                "id": "agg", "op": "aggregate", "inputs": ["sales"], "columns": ["c04"],
                "options": {"group_by": [], "aggregations": [{"output": "amount_sum", "reducer": "sum", "column": "c04", "count_mode": None, "filters": [], "quantile": None}]},
            },
        ],
        "result": {
            "kind": "scalar", "source": "agg",
            "fields": [{"field": "amount_sum", "source_field": "amount_sum", "type": "integer", "unit": "CNY", "nullable": True}],
            "key_columns": [], "order_by": [], "chart": None,
        },
        "boundary": None,
    })
    dead_err = _validate_step_filter_consistency("2月销售额与订单数", dead_filter, {"sales": profile})
    assert dead_err is not None and "NOT connected" in dead_err

    connected = PlanOut.model_validate({
        **dead_filter.model_dump(mode="json"),
        "steps": [
            dead_filter.steps[0].model_dump(mode="json"),
            {**dead_filter.steps[1].model_dump(mode="json"), "inputs": ["f_feb"]},
        ],
    })
    assert _validate_step_filter_consistency("2月销售额与订单数", connected, {"sales": profile}) is None


def test_ground_conclusion_filters_out_of_schema_next_questions():
    profile = ProfileOut.model_validate({
        "profile_id": "prof_1",
        "dataset_id": "sales",
        "row_count": 320,
        "issue_codes": [],
        "columns": [
            {"id": "c01", "dataset_id": "sales", "label": "order_date", "kind": "date", "nullable": False, "null_count": 0, "parse_errors": 0},
            {"id": "c02", "dataset_id": "sales", "label": "region", "kind": "text", "nullable": False, "null_count": 0, "parse_errors": 0},
            {"id": "c03", "dataset_id": "sales", "label": "customer_tier", "kind": "text", "nullable": False, "null_count": 0, "parse_errors": 0},
            {"id": "c04", "dataset_id": "sales", "label": "revenue_cny", "kind": "decimal", "nullable": False, "null_count": 0, "parse_errors": 0},
        ],
    })
    steps = [
        InvestigationStepResult(
            step_index=1,
            title="抖音直播退款统计",
            rationale="排查高退款渠道",
            status="completed",
            basis_text="筛选：无筛选；分组：channel",
            output_kind="scalar",
            metrics=[{"name": "revenue_cny", "value": 94616.81, "unit": "CNY", "row_count": 83}],
            row_count=83,
            elapsed_ms=50,
        ),
    ]
    draft = {
        "action": "conclude",
        "headline": "抖音直播退款偏高",
        "summary": "抖音直播营收为 94,616.81 元。",
        "findings": [{"claim": "抖音直播共 83 单，营收 94,616.81 元。", "evidence_steps": [1]}],
        "caveats": [],
        "next_questions": [
            "抖音直播美妆个护的退款是否集中在特定主播或场次？",
            "高折扣直播场次的退款率是否系统性高于常规场次？",
            "按 customer_tier 拆解抖音直播的退款订单分布",
        ],
    }
    report = _ground_conclusion(
        "帮我全面诊断各渠道退款风险",
        draft,
        steps,
        model_alias="deepseek-flash",
        total_elapsed_ms=100,
        profiles={"sales": profile},
    )
    assert report.next_questions == ["按 customer_tier 拆解抖音直播的退款订单分布"]

    # If all suggestions are out-of-schema, synthesize executable fallbacks from real columns.
    all_bad = {**draft, "next_questions": ["是否缺货导致下滑？", "退款是否集中在特定主播？"]}
    report_fb = _ground_conclusion(
        "帮我全面诊断",
        all_bad,
        steps,
        model_alias="deepseek-flash",
        total_elapsed_ms=100,
        profiles={"sales": profile},
    )
    assert len(report_fb.next_questions) >= 1
    assert all("主播" not in q and "缺货" not in q for q in report_fb.next_questions)


def test_investigation_end_to_end_api_and_delete_dataset_safety(tmp_path: Path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)

    store = RunStore(tmp_path / "db.sqlite")
    executor = LocalExecutor(store, tmp_path, entry)

    feb_plan = {
        "route": "dsl",
        "steps": [
            {
                "id": "s1", "op": "filter", "inputs": ["sales"], "columns": ["c01", "c04"],
                "options": {"filters": [
                    {"column_id": "c01", "operator": "gte", "value": "2026-02-01"},
                    {"column_id": "c01", "operator": "lte", "value": "2026-02-28"},
                ]},
            },
            {
                "id": "s2", "op": "aggregate", "inputs": ["s1"], "columns": ["c04"],
                "options": {"group_by": [], "aggregations": [
                    {"output": "total_sales", "reducer": "sum", "column": "c04"},
                ]},
            },
        ],
        "result": {
            "kind": "scalar", "source": "s2",
            "fields": [{"field": "total_sales", "source_field": "total_sales", "type": "integer", "unit": "CNY", "nullable": True}],
            "key_columns": [], "order_by": [], "chart": None,
        },
        "boundary": None,
    }
    mar_by_cat_plan = {
        "route": "dsl",
        "steps": [
            {
                "id": "s1", "op": "filter", "inputs": ["sales"], "columns": ["c01", "c02", "c04"],
                "options": {"filters": [
                    {"column_id": "c01", "operator": "gte", "value": "2026-03-01"},
                    {"column_id": "c01", "operator": "lte", "value": "2026-03-31"},
                ]},
            },
            {
                "id": "s2", "op": "aggregate", "inputs": ["s1"], "columns": ["c02", "c04"],
                "options": {"group_by": ["c02"], "aggregations": [
                    {"output": "total_sales", "reducer": "sum", "column": "c04"},
                ]},
            },
        ],
        "result": {
            "kind": "table", "source": "s2",
            "fields": [
                {"field": "category", "source_field": "c02", "type": "string", "unit": None, "nullable": False},
                {"field": "total_sales", "source_field": "total_sales", "type": "integer", "unit": "CNY", "nullable": True},
            ],
            "key_columns": ["category"], "order_by": [], "chart": None,
        },
        "boundary": None,
    }

    calls = {"n": 0}

    def mock_proposer(messages, call_idx):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"action": "query", "title": "统计2月销售额", "rationale": "建立2月基线", "plan": feb_plan}
        if calls["n"] == 2:
            return {"action": "query", "title": "按品类拆解3月销售额", "rationale": "定位3月主要驱动品类", "plan": mar_by_cat_plan}
        return {
            "action": "conclude",
            "headline": "3月家居品类贡献了主要销售额增量",
            "summary": "2月整体销售额为 500 CNY；3月仅家居品类就达到 1600 CNY，食品为 500 CNY。",
            "findings": [
                {"claim": "2月总销售额为 500 CNY。", "evidence_steps": [1]},
                {"claim": "3月家居销售额为 1600 CNY，食品为 500 CNY。", "evidence_steps": [2]},
            ],
            "caveats": [],
            "next_questions": ["按地区拆解 3 月家居销售额"],
        }

    from agent_app.api.scenarios import InteractiveDemoPlanner

    runtime = InteractiveRuntime(
        executor=executor,
        store=store,
        image_id=IMAGE,
        planner=InteractiveDemoPlanner(),
        checkpoint_db_path=tmp_path / "checkpoints.sqlite",
        published_root=tmp_path / "published",
        logs_root=tmp_path / "logs",
        inputs_root=tmp_path / "inputs",
        investigation_proposer=mock_proposer,
    )
    app = create_app(runtime=runtime, enable_rag=False, enable_mcp=False)
    with TestClient(app) as client:
        sess = client.post("/api/sessions", json={"title": "Inv Test"}).json()
        sid, tid = sess["session_id"], sess["thread_id"]
        headers = {"X-Session-Id": sid}
        up = client.post(
            f"/api/sessions/{sid}/datasets",
            headers=headers,
            data={"dataset_id": "sales"},
            files={"file": ("sales.csv", SALES_CSV, "text/csv")},
        )
        assert up.status_code == 201, up.text
        assert client.post(f"/api/sessions/{sid}/datasets/sales/profile", headers=headers).status_code == 200

        res = client.post(
            "/api/runs",
            headers=headers,
            json={"thread_id": tid, "question": "为什么 3 月销售额比 2 月高这么多？", "dataset_ids": ["sales"]},
        )
        assert res.status_code == 202, res.text
        run_id = res.json()["run_id"]
        # Wait via SSE stream or poll
        for _ in range(100):
            detail = client.get(f"/api/runs/{run_id}", headers=headers).json()
            if detail["status"] in {"SUCCEEDED", "FAILED"}:
                break
        assert detail["status"] == "SUCCEEDED", detail
        assert detail["route"] == "investigation"
        assert detail["outcome_kind"] == "investigation"
        assert detail["verification_level"] == "verified_dsl"
        inv = detail["investigation"]
        assert inv is not None
        assert len(inv["steps"]) == 2
        assert inv["steps"][0]["metrics"][0]["value"] == 500
        assert {row["category"]: row["total_sales"] for row in inv["steps"][1]["table_rows"]} == {
            "家居": 1600,
            "食品": 500,
        }
        assert "1600" in inv["summary"]
        assert inv["next_questions"] == ["按地区拆解 3 月家居销售额"]

        # Verify P0 safety: deleting dataset after investigation must not cause 500s
        assert client.delete(f"/api/sessions/{sid}/datasets/sales", headers=headers).status_code == 200
        assert client.get(f"/api/sessions/{sid}/state", headers=headers).status_code == 200
        assert client.get("/api/runs", headers=headers).status_code == 200
        after_del = client.get(f"/api/runs/{run_id}", headers=headers)
        assert after_del.status_code == 200
        assert after_del.json()["investigation"] is None


def test_ground_conclusion_preserves_grounded_recommendations_and_sentences():
    steps = [
        InvestigationStepResult(
            step_index=1,
            title="按月渠道退款金额",
            rationale="拆解渠道与月份退款分布",
            status="completed",
            route="dsl",
            verification_level="verified_dsl",
            output_kind="table",
            table_columns=["month", "channel", "refund_amount"],
            table_rows=[
                {"month": "2026-01", "channel": "直播带货", "refund_amount": 99444.25},
                {"month": "2026-02", "channel": "直播带货", "refund_amount": 134082.25},
            ],
            table_units={"refund_amount": "CNY"},
            row_count=2,
            elapsed_ms=420,
        ),
    ]
    # Summary has 1 grounded sentence + 1 hallucinated mental-math sentence; recommendations has 2 valid + 1 hallucinated.
    draft = {
        "headline": "2026年1—2月直播带货退款持续攀升",
        "summary": "2026年1—2月直播带货退款金额由 9.94 万元升至 13.41 万元（134,082.25 元）。内部模型瞎猜环比暴涨了 999.9%。",
        "findings": [
            {"claim": "直播带货 2026-02 退款金额达到 134,082.25 元。", "evidence_steps": [1]},
        ],
        "recommendations": [
            "优先复盘直播带货渠道的售后履约与宣传口径一致性，收紧高退款商品的选品与质检门槛。",
            "针对 2026-02 退款金额达 134,082.25 元（13.41 万元）的直播渠道建立周度退款预警看板。",
            "瞎编一条含未核验数字 888888 元的建议。",
        ],
    }
    report = _ground_conclusion(
        "为什么退款率异常波动？请给出改进建议",
        draft,
        steps,
        model_alias="deepseek-flash",
        total_elapsed_ms=800,
    )
    assert report.headline == "2026年1—2月直播带货退款持续攀升"
    assert "9.94" in report.summary and "13.41" in report.summary
    assert "999.9%" not in report.summary
    assert len(report.recommendations) == 2
    assert all("888888" not in r for r in report.recommendations)

    # Also verify deterministic fallback joins multi-dimensional columns cleanly (month · channel)
    fallback = _ground_conclusion(
        "为什么退款异常？",
        None,
        steps,
        model_alias="deepseek-flash",
        total_elapsed_ms=800,
    )
    assert "2026-01 · 直播带货" in fallback.findings[0].claim
