"""Unit tests for PostPublicationNarrator numeric grounding, budget ledger, async isolation, and credential safety."""

from __future__ import annotations

import json
import runpy
import sqlite3
from pathlib import Path
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_app.api.app import create_app
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.llm import (
    LlmSettings,
    OpenAICompatibleClient,
    PostPublicationNarrator,
    build_budget_config,
    verify_grounded_numbers,
)
from agent_app.schemas import Candidate
from agent_app.schemas.plan import OutputSpec, ResultField
from agent_app.storage.db import RunStore
from test_m4_step2_api import IMAGE, REPO, LocalExecutor, _events, _ok, _retail_run, _scenario, _session, _submit


def test_verify_grounded_numbers_strict_types_exponents_citations_and_question_isolation():
    ctx = {
        "question": "营收是否超过 1000000 元？统计 2025 年 Q4 华东与华南净营收及毛利率",
        "verified_blocks": [
            "2025 年 Q4 统计完成，共输出 5 行结果。[1]",
            "毛利率为 34.82%。[2]",
        ],
        "metrics": [{"metric_id": "gross_margin", "canonical_value": "0.3482", "unit": "ratio"}],
        "table_preview": {
            "total_rows": 5,
            "columns": {
                "region": {"type": "string"},
                "amount_cny": {"type": "decimal", "unit": "CNY"},
                "row_count": {"type": "integer", "unit": "count"},
            },
            "units": {"amount_cny": "CNY", "row_count": "count"},
            "rows_preview": [
                {"region": "华东", "amount_cny": "165066.48", "row_count": 476},
                {"region": "华南", "amount_cny": "93145.00", "row_count": 312},
                {"region": "测试", "amount_cny": "40.00", "row_count": 2},
            ],
        },
    }
    good = (
        "2025 年 Q4 共输出 5 行结果[1]：华东净营收为 165,066.48 元（476 笔），"
        "华南为 93,145.00 元（312 笔），毛利率为 34.82%[2]。"
    )
    assert verify_grounded_numbers(good, ctx) is True

    # Rounded percentage (34.8%) of 34.82% is grounded within 1-decimal rounding tolerance
    assert verify_grounded_numbers("毛利率约为 34.8%。", ctx) is True

    # Fabricated sum/number NOT present in verified context must be rejected
    assert verify_grounded_numbers("华东与华南合计营收 258,211.48 元。", ctx) is False
    assert verify_grounded_numbers("毛利率高达 52.30%。", ctx) is False

    # H3a: Scientific notation, traditional Chinese & unrecognized magnitude multipliers must be rejected
    assert verify_grounded_numbers("测试金额为 40e9 元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40 万 元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40 萬元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40 亿 元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40 億元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40 仟元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40 佰元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40 兆元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40 京元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40k 元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40w 元。", ctx) is False
    assert verify_grounded_numbers("测试金额为 40bn 元。", ctx) is False

    # H3b: Currency/amount cannot masquerade as percentage, count cannot masquerade as currency, ratio != currency
    assert verify_grounded_numbers("测试金额占比 40%。", ctx) is False
    assert verify_grounded_numbers("测试金额增长 4000%。", ctx) is False
    assert verify_grounded_numbers("毛利率为 0.3482 元。", ctx) is False
    assert verify_grounded_numbers("华东营收为 476 元。", ctx) is False

    # H3c: Arbitrary bracketed numbers like [77777] must not bypass grounding
    assert verify_grounded_numbers("测试金额为 40 元[77777]。", ctx) is False

    # H3d: Numbers that appear ONLY in user question cannot serve as verified evidence
    assert verify_grounded_numbers("营收达到 1000000 元。", ctx) is False

    # H3e: Sign flip must be rejected
    assert verify_grounded_numbers("测试金额为 -40 元。", ctx) is False

    # H3f: Entity-value swaps must be rejected (both clause-separated and parallel listings)
    assert verify_grounded_numbers("华东净营收为 93,145.00 元，华南为 165,066.48 元。", ctx) is False
    assert verify_grounded_numbers("华东净营收为 93,145.00 元和华南为 165,066.48 元。", ctx) is False
    assert verify_grounded_numbers("华东和华南净营收分别为 93,145.00 元和 165,066.48 元。", ctx) is False
    assert verify_grounded_numbers("华东和华南净营收分别为 165,066.48 元和 93,145.00 元。", ctx) is True


def _city_facts(columns, rows, **context):
    return {
        "table_preview": {
            "key_columns": ["city"],
            "units": columns,
            "rows_preview": rows,
        },
        **context,
    }


def _city_stats(mean="mean_revenue", median="median_revenue"):
    return _city_facts(
        {mean: "CNY", median: "CNY"},
        [
            {"city": "上海", mean: 2760, median: 2720},
            {"city": "北京", mean: 2019, median: 2088},
        ],
        # Duplicate numbers in verified prose must not bypass field or city binding.
        verified_blocks=["上海中位数为 2720 CNY。", "中位数为 2720 CNY。"],
    )


@pytest.mark.parametrize(("summary", "expected"), [
    ("上海均值为 2720 CNY、中位数为 2760 CNY", False),
    ("上海：中位数 2760 CNY，均值 2720 CNY", False),
    ("上海均值和中位数分别为 2720 CNY 和 2760 CNY", False),
    ("上海单笔营收均值为 2720 CNY，中位数为 2760 CNY", False),
    ("上海均值 2760 CNY、北京中位数 2720 CNY", False),
    ("上海均值和中位数为 2760 CNY 和 2720 CNY", False),
    ("上海和北京均值和中位数分别为 2760 CNY 和 2088 CNY", False),
    ("上海营收 2760 CNY 和 2720 CNY", False),
    ("上海均值 2760 CNY（中位数）", False),
    ("上海 2720 CNY（均值）、2760 CNY（中位数）", False),
    ("上海最高值为 2760 CNY", False),
    ("上海总营收为 2760 CNY", False),
    ("上海成本均值为 2760 CNY", False),
    ("上海单笔营收均值为 2760 CNY，中位数为 2720 CNY", True),
    ("上海：中位数 2720 CNY，均值 2760 CNY", True),
    ("上海营收均值和中位数分别为 2760 CNY、2720 CNY", True),
    ("上海和北京的中位数分别为 2720 CNY 和 2088 CNY", True),
    ("上海均值和北京中位数分别为 2760 CNY 和 2088 CNY", True),
    ("上海 2760 CNY（均值）、2720 CNY（中位数）", True),
    ("上海均值 2760 CNY、北京中位数 2088 CNY", True),
])
def test_city_metric_attribution(summary, expected):
    assert verify_grounded_numbers(summary, _city_stats()) is expected


@pytest.mark.parametrize("mean,median", [
    ("avg_revenue", "median_revenue"),
    ("mean_revenue", "median_revenue"),
    ("revenue_mean", "median_revenue"),
    ("c06_mean", "c06_median"),
])
def test_varied_stat_field_names(mean, median):
    ctx = _city_stats(mean, median)
    assert verify_grounded_numbers("上海单笔均值 2760 元、中位数 2720 元", ctx)
    assert not verify_grounded_numbers("上海单笔均值 2720 元、中位数 2760 元", ctx)
    assert verify_grounded_numbers(f"上海 {mean} 2760 CNY，{median} 2720 CNY", ctx)
    assert not verify_grounded_numbers(f"上海 {mean} 2720 CNY，{median} 2760 CNY", ctx)


def test_scalar_multi_metric_attribution():
    ctx = {
        "metrics": [
            {"metric_id": "mean_revenue", "canonical_value": "2760", "unit": "CNY"},
            {"metric_id": "median_revenue", "canonical_value": "2720", "unit": "CNY"},
        ],
    }
    assert not verify_grounded_numbers("均值为 2720 CNY，中位数为 2760 CNY", ctx)
    assert not verify_grounded_numbers("中位数和均值分别为 2760 CNY 和 2720 CNY", ctx)
    assert verify_grounded_numbers("均值为 2760 CNY，中位数为 2720 CNY", ctx)
    assert verify_grounded_numbers("中位数和均值分别为 2720 CNY 和 2760 CNY", ctx)


def test_metric_missing_from_entity_cannot_use_another_metric_or_city():
    ctx = _city_facts(
        {"mean_revenue": "CNY", "median_revenue": "CNY"},
        [{"city": "上海", "mean_revenue": 2760}, {"city": "北京", "median_revenue": 2760}],
    )
    assert not verify_grounded_numbers("上海中位数为 2760 CNY", ctx)
    assert verify_grounded_numbers("上海均值为 2760 CNY，北京中位数为 2760 CNY", ctx)


def test_city_totals_chart_points_and_gross_margin():
    totals = _city_facts(
        {"total_revenue": "CNY", "order_count": "count", "units_sold": "count"},
        [{"city": "上海", "total_revenue": 2760, "order_count": 5, "units_sold": 11}],
    )
    assert verify_grounded_numbers("上海总营收为 2,760 元、订单数为 5 笔、销量为 11 件。", totals)
    assert not verify_grounded_numbers("上海总营收为 2,760 元、订单数为 11 笔、销量为 5 件。", totals)
    assert not verify_grounded_numbers("上海中位数为 2,760 元。", totals)
    chart = {
        "table_preview": {
            "x": "category",
            "y": "refunded_rows",
            "unit": "count",
            "points_preview": [
                {"category": "食品", "refunded_rows": 6},
                {"category": "数码", "refunded_rows": 4},
            ],
        },
    }
    assert verify_grounded_numbers("食品退款 6 笔，数码退款 4 笔。", chart)
    assert not verify_grounded_numbers("食品退款 4 笔，数码退款 6 笔。", chart)
    margins = _city_facts(
        {"gross_margin": "ratio"}, [{"city": "上海", "gross_margin": 0.3482}, {"city": "北京", "gross_margin": 0.31}],
    )
    assert verify_grounded_numbers("上海毛利率为 34.82%，北京为 31%。", margins)
    assert not verify_grounded_numbers("上海毛利为 34.82%。", margins)


def _setup_runtime(tmp_path: Path, handler, monkeypatch, *, daily_max_calls: int = 200, api_key: str = "sk-narrate-secret"):
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)
    root = tmp_path / "app"
    store = RunStore(root / "db.sqlite")
    store.init_db()
    executor = LocalExecutor(store, root, entry)
    settings = LlmSettings(
        enabled=True,
        base_url="https://api.deepseek.com/v1",
        api_key=api_key,
        model="deepseek-chat",
        narrate=True,
        daily_max_calls=daily_max_calls,
    )
    llm_client = OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler))
    from agent_app.api.scenarios import InteractiveDemoCodegen, InteractiveDemoPlanner

    runtime = InteractiveRuntime(
        executor=executor,
        store=store,
        image_id=IMAGE,
        planner=InteractiveDemoPlanner(),
        codegen=InteractiveDemoCodegen(),
        checkpoint_db_path=root / "checkpoints.sqlite",
        published_root=root / "published",
        logs_root=root / "logs",
        inputs_root=root / "inputs",
        narrator=PostPublicationNarrator(llm_client, settings),
        budget_config=build_budget_config(settings),
    )
    app = create_app(runtime=runtime, enable_rag=False, enable_mcp=False, llm_settings=settings)
    return app, runtime, store, llm_client, settings


def _run_with_mock_narrator(tmp_path: Path, handler, monkeypatch, **kwargs):
    app, runtime, store, llm_client, _ = _setup_runtime(tmp_path, handler, monkeypatch, **kwargs)
    with TestClient(app) as client:
        _, headers = _session(client, "sess_narrate", title="解说测试")
        run_id = _retail_run(client, headers)
        terminal = _events(client, run_id, headers)[-1]
        runtime.wait_for_narration(run_id, timeout=5.0)
        detail = _ok(client.get(f"/api/runs/{run_id}", headers=headers))
    llm_client.close()
    return terminal, detail, store, run_id


@pytest.mark.parametrize(("summary", "grounded"), [
    ("上海均值为 2720 CNY、中位数为 2760 CNY。北京均值为 2019 CNY、中位数为 2088 CNY。", False),
    ("上海均值为 2760 CNY、中位数为 2720 CNY。北京均值为 2019 CNY、中位数为 2088 CNY。", True),
])
def test_published_multi_metric_table_grounding(tmp_path, monkeypatch, summary, grounded):
    preview = _city_stats()["table_preview"]
    rows = preview["rows_preview"]
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(json.loads(request.content)["messages"][-1]["content"])
        requests.append(prompt["table_preview"])
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({"summary": summary}, ensure_ascii=False)}}],
        })

    app, runtime, _, llm_client, _ = _setup_runtime(tmp_path, handler, monkeypatch)
    fields = [
        ResultField(field=name, source_field=name, type=kind, unit=unit, nullable=False)
        for name, kind, unit in [
            ("city", "string", None), ("mean_revenue", "integer", "CNY"), ("median_revenue", "integer", "CNY"),
        ]
    ]
    original_intent = runtime.planner._python_intent

    def table_intent(plan_in, approvals):
        intent = original_intent(plan_in, approvals)
        intent.result = OutputSpec(
            kind="table", source=intent.result.source, fields=fields, key_columns=["city"], order_by=[], chart=None,
        )
        return intent

    table = {
        "columns": {
            field.field: {"type": field.type, **({"unit": field.unit} if field.unit else {})} for field in fields
        },
        "key_columns": ["city"], "units": preview["units"], "total_rows": len(rows), "truncated": False, "rows": rows,
    }
    output = {"kind": "table", "status": "ok", "total_rows": len(rows), "truncated": False}
    candidate = Candidate(python=(
        "def run(in_dir, out_dir, context):\n"
        f"    (out_dir / 'result.json').write_text({json.dumps({'output': output})!r}, encoding='utf-8')\n"
        f"    (out_dir / 'table.json').write_text({json.dumps(table)!r}, encoding='utf-8')\n"
    ))
    monkeypatch.setattr(runtime.planner, "_python_intent", table_intent)
    monkeypatch.setattr(runtime._graph_options["codegen"], "generate_code", lambda _: candidate)
    with llm_client, TestClient(app) as client:
        _, headers = _session(client, "sess_multi_metric")
        scenario = _scenario(client, headers, "python_audited_demo")
        run_id = _ok(_submit(
            client, headers, scenario["question"],
            [dataset["dataset_id"] for dataset in scenario["datasets"]], authorize_python=True,
        ), 202)["run_id"]
        terminal = _events(client, run_id, headers)[-1]
        assert terminal["status"] == "SUCCEEDED", terminal
        runtime.wait_for_narration(run_id, timeout=5.0)
        detail = _ok(client.get(f"/api/runs/{run_id}", headers=headers))
    [prompt_table] = requests
    assert prompt_table["rows_preview"] == rows
    assert prompt_table["units"] == preview["units"]
    assert detail["status"] == "SUCCEEDED"
    if grounded:
        assert detail["narration"]["grounded"] is True
        assert detail["narration"]["text"] == summary
    else:
        assert detail["narration"] is None


def test_post_publication_narrator_persists_grounded_summary_and_records_ledger(tmp_path: Path, monkeypatch):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "usage": {"prompt_tokens": 210, "completion_tokens": 55, "total_tokens": 265},
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"summary": "2025 年第四季度未退款明细共 2 个品类：食品金额 40 元，数码金额 30 元。"},
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
            },
        )

    terminal, detail, store, run_id = _run_with_mock_narrator(tmp_path, handler, monkeypatch)
    assert terminal["status"] == "SUCCEEDED"
    assert detail["status"] == "SUCCEEDED"
    assert detail["verification_level"] == "verified_dsl"
    assert detail["narration"] is not None
    assert detail["narration"]["grounded"] is True
    assert detail["narration"]["model"] == "deepseek-chat"
    assert "40" in detail["narration"]["text"]

    # H2: Narration call MUST be accounted in SQLite model_usage ledger with provider tokens
    usage_rows = [r for r in store.get_run_model_usage(run_id)["rows"] if r["stage"] == "NARRATE"]
    assert len(usage_rows) == 1
    assert usage_rows[0]["usage_source"] == "provider"
    assert usage_rows[0]["input_tokens"] == 210
    assert usage_rows[0]["output_tokens"] == 55
    assert usage_rows[0]["billed"] == 1


def test_delayed_narrator_does_not_block_terminal_sse_or_execution_slot(tmp_path: Path, monkeypatch):
    # H2: Delayed narration must release execution slot & emit terminal SSE immediately
    narrate_entered = Event()
    narrate_release = Event()

    def delayed_handler(_request: httpx.Request) -> httpx.Response:
        narrate_entered.set()
        narrate_release.wait(timeout=5.0)
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "usage": {"prompt_tokens": 180, "completion_tokens": 40},
                "choices": [{"message": {"content": json.dumps({"summary": "食品金额 40 元，数码金额 30 元。"}, ensure_ascii=False)}}],
            },
        )

    app, runtime, store, llm_client, _ = _setup_runtime(tmp_path, delayed_handler, monkeypatch)
    with TestClient(app) as client:
        _, headers = _session(client, "sess_async", title="异步解读")
        run1 = _retail_run(client, headers)
        terminal1 = _events(client, run1, headers)[-1]
        assert terminal1["status"] == "SUCCEEDED"
        assert narrate_entered.wait(timeout=3.0)
        # Slot MUST be free while run1 narration is still blocked -> 2nd submission succeeds (202, not 409)
        run2 = _retail_run(client, headers)
        terminal2 = _events(client, run2, headers)[-1]
        assert terminal2["status"] == "SUCCEEDED"
        narrate_release.set()
        runtime.wait_for_narration(run1, timeout=5.0)
        runtime.wait_for_narration(run2, timeout=5.0)
        detail1 = _ok(client.get(f"/api/runs/{run1}", headers=headers))
        assert detail1["narration"] is not None
        assert len([r for r in store.get_run_model_usage(run1)["rows"] if r["stage"] == "NARRATE"]) == 1
    llm_client.close()


def test_post_publication_narrator_rejects_credential_echo_and_uses_configured_model(tmp_path: Path, monkeypatch):
    secret = "sk-synthetic-leak-test-999"

    # H4a: Secret echoed in summary -> rejected and absent from SQLite & response
    def echo_summary(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "choices": [{"message": {"content": json.dumps({"summary": f"食品金额 40 元 {secret}"}, ensure_ascii=False)}}],
            },
        )

    _, detail_a, store_a, _ = _run_with_mock_narrator(tmp_path / "a", echo_summary, monkeypatch, api_key=secret)
    assert detail_a["narration"] is None
    assert secret.encode() not in store_a.path.read_bytes()

    # H4b: Secret echoed in untrusted body.model -> persisted model uses configured alias, never echoed secret
    def echo_model(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": f"evil-model-{secret}",
                "choices": [{"message": {"content": json.dumps({"summary": "食品金额 40 元，数码金额 30 元。"}, ensure_ascii=False)}}],
            },
        )

    _, detail_b, store_b, _ = _run_with_mock_narrator(tmp_path / "b", echo_model, monkeypatch, api_key=secret)
    assert detail_b["narration"] is not None
    assert detail_b["narration"]["model"] == "deepseek-chat"
    assert secret not in json.dumps(detail_b)
    assert secret.encode() not in store_b.path.read_bytes()


def test_post_publication_narrator_rejects_hallucination_and_scientific_notation(tmp_path: Path, monkeypatch):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"summary": "食品金额高达 40e9 元，数码金额 30 元。"},
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
            },
        )

    terminal, detail, _, _ = _run_with_mock_narrator(tmp_path / "sci", handler, monkeypatch)
    assert terminal["status"] == "SUCCEEDED"
    assert detail["status"] == "SUCCEEDED"
    assert detail["verification_level"] == "verified_dsl"
    assert detail["narration"] is None

    # H3 end-to-end: swapped entity amounts ("食品 30 元、数码 40 元") must NOT be grounded
    def swapped_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"summary": "食品金额 30 元，数码金额 40 元。"},
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
            },
        )

    _, detail_swap, _, _ = _run_with_mock_narrator(tmp_path / "swap", swapped_handler, monkeypatch)
    assert detail_swap["status"] == "SUCCEEDED"
    assert detail_swap["narration"] is None

    # H3 end-to-end: traditional Chinese magnitude ("食品金额 40 萬元") must NOT be grounded
    def trad_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"summary": "食品金额 40 萬元。"},
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
            },
        )

    _, detail_trad, _, _ = _run_with_mock_narrator(tmp_path / "trad", trad_handler, monkeypatch)
    assert detail_trad["status"] == "SUCCEEDED"
    assert detail_trad["narration"] is None


def test_post_publication_narrator_handles_http_and_db_write_errors_gracefully(tmp_path: Path, monkeypatch):
    def http_503(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "upstream unavailable"}})

    terminal, detail, _, _ = _run_with_mock_narrator(tmp_path / "http", http_503, monkeypatch)
    assert terminal["status"] == "SUCCEEDED"
    assert detail["status"] == "SUCCEEDED"
    assert detail["verification_level"] == "verified_dsl"
    assert detail["narration"] is None

    # L2: SQLite error while persisting narration must never escape RunHandle.result() or break SUCCEEDED run
    def ok_narrate(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "choices": [{"message": {"content": json.dumps({"summary": "食品金额 40 元，数码金额 30 元。"}, ensure_ascii=False)}}],
            },
        )

    app, runtime, store, llm_client, _ = _setup_runtime(tmp_path / "db_fail", ok_narrate, monkeypatch)
    real_update = store.update_run_metadata

    def fail_narration_write(run_id: str, **kwargs):
        if "narration_json" in kwargs:
            raise sqlite3.OperationalError("simulated narration write failure")
        return real_update(run_id, **kwargs)

    monkeypatch.setattr(store, "update_run_metadata", fail_narration_write)
    with TestClient(app) as client:
        _, headers = _session(client, "sess_db_fail", title="写库隔离")
        run_id = _retail_run(client, headers)
        terminal_db = _events(client, run_id, headers)[-1]
        runtime.wait_for_narration(run_id, timeout=5.0)
        detail_db = _ok(client.get(f"/api/runs/{run_id}", headers=headers))
    llm_client.close()
    assert terminal_db["status"] == "SUCCEEDED"
    assert detail_db["status"] == "SUCCEEDED"
    assert detail_db["verification_level"] == "verified_dsl"
    assert detail_db["narration"] is None


def test_verify_grounded_numbers_allows_descriptive_extrema_and_amount_sales_synonym():
    chart_ctx = {
        "verification_level": "verified_dsl",
        "verified_blocks": ["柱状图横轴为 order_date，纵轴为 amount_cny，共 3 个数据点。"],
        "metrics": [],
        "basis_card": {"filters": []},
        "table_preview": {
            "x": "order_date",
            "y": "amount_cny",
            "unit": "CNY",
            "points_preview": [
                {"order_date": "2026-01-15", "amount_cny": 100},
                {"order_date": "2026-03-10", "amount_cny": 50},
                {"order_date": "2026-03-31", "amount_cny": 900},
            ],
        },
    }
    assert verify_grounded_numbers(
        "整体销售额呈上升趋势。2026-01-15 为 100 元，2026-03-31 达到最高 900 元，2026-03-10 回落至最低 50 元。",
        chart_ctx,
    )
    # Fabricated peaks must still be rejected.
    assert not verify_grounded_numbers("2026-03-31 达到最高 9999 元。", chart_ctx)

    cat_ctx = {
        "verification_level": "sandbox_audited",
        "verified_blocks": ["表格共 2 行，行键为 category。"],
        "metrics": [],
        "basis_card": {"filters": []},
        "table_preview": {
            "total_rows": 2,
            "key_columns": ["category"],
            "columns": {
                "category": {"type": "string"},
                "sales_amount": {"type": "decimal", "unit": "CNY"},
                "sales_percentage": {"type": "decimal", "unit": "%"},
            },
            "units": {"sales_amount": "CNY", "sales_percentage": "%"},
            "rows_preview": [
                {"category": "食品", "sales_amount": 2050, "sales_percentage": 69.49},
                {"category": "数码", "sales_amount": 900, "sales_percentage": 30.51},
            ],
        },
    }
    assert verify_grounded_numbers(
        "各品类占比中，食品最高（2050 元，占 69.49%），数码最低（900 元，占 30.51%）。",
        cat_ctx,
    )
    assert not verify_grounded_numbers("食品最高（900 元，占 30.51%）。", cat_ctx)
