"""Unit tests for Stage 4 telemetry, cached token persistence, observability API, and eval helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient

from agent_app.api.app import create_app
from agent_app.budget import BudgetConfig, BudgetGuard, ModelCallMetadata, ModelPrice, consume_model_usage
from agent_app.evals import DEFAULT_EVAL_CASES, render_scorecard_markdown, write_synthetic_eval_dataset
from agent_app.graph.trace import TraceWriter
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.observability import build_observability_summary, percentile, summarize_run_telemetry
from agent_app.storage.db import RunStore


def _make_stub_runtime(tmp_path: Path) -> InteractiveRuntime:
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()

    class _NoopExecutor:
        def startup_cleanup(self, **_kwargs) -> None:
            pass

        def close(self) -> None:
            pass

    class _NoopPlanner:
        def propose_plan(self, *_args, **_kwargs):
            raise NotImplementedError

    return InteractiveRuntime(
        executor=_NoopExecutor(),  # type: ignore[arg-type]
        store=store,
        image_id="sha256:" + "0" * 64,
        checkpoint_db_path=tmp_path / "checkpoints.sqlite",
        published_root=tmp_path / "published",
        logs_root=tmp_path / "logs",
        inputs_root=tmp_path / "inputs",
        planner=_NoopPlanner(),  # type: ignore[arg-type]
    )


def test_cached_input_tokens_migration_and_budget_recording(tmp_path: Path):
    db_path = tmp_path / "legacy.sqlite"
    store = RunStore(db_path)
    store.init_db()

    # Simulate pre-Stage-4 DB without cached_input_tokens column
    with sqlite3.connect(db_path) as conn:
        conn.execute("ALTER TABLE model_usage RENAME TO model_usage_old")
        conn.execute(
            """
            CREATE TABLE model_usage (
                usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                utc_day TEXT NOT NULL,
                stage TEXT NOT NULL CHECK (stage IN ('PLAN', 'CODEGEN', 'SELF_HEAL', 'NARRATE')),
                attempt INTEGER NOT NULL CHECK (attempt > 0),
                transport_retry INTEGER NOT NULL CHECK (transport_retry IN (0, 1)),
                provider TEXT NOT NULL,
                model_alias TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                pricing_version TEXT NOT NULL,
                usage_source TEXT NOT NULL CHECK (usage_source IN ('provider', 'estimated', 'offline_fixture')),
                input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
                output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
                input_tokens_observed INTEGER NOT NULL CHECK (input_tokens_observed IN (0, 1)),
                output_tokens_observed INTEGER NOT NULL CHECK (output_tokens_observed IN (0, 1)),
                cost_usd TEXT NOT NULL,
                billed INTEGER NOT NULL CHECK (billed IN (0, 1)),
                status TEXT NOT NULL CHECK (status IN ('reserved', 'succeeded', 'failed', 'uncertain')),
                created_at_utc TEXT NOT NULL
            )
            """
        )
        conn.execute("DROP TABLE model_usage_old")

    # Re-running init_schema must add cached_input_tokens non-destructively
    store.init_db()
    with sqlite3.connect(db_path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(model_usage)")}
    assert "cached_input_tokens" in cols

    # Verify BudgetGuard + consume_model_usage thread cached_input_tokens through to SQLite
    class _CachedProvider:
        def consume_last_usage_detail(self):
            return 1200, 300, "provider", 900

    class _LegacyProvider:
        def consume_last_usage(self):
            return 500, 120, "provider"

    base_meta = ModelCallMetadata(
        provider="deepseek",
        model_alias="deepseek-chat",
        prompt_version="llm_plan_v4",
        schema_version="rfc_0_2",
        max_output_tokens=800,
    )
    meta_cached = consume_model_usage(_CachedProvider(), base_meta)
    assert meta_cached.cached_input_tokens == 900

    meta_legacy = consume_model_usage(_LegacyProvider(), base_meta)
    assert meta_legacy.cached_input_tokens == 0

    cfg = BudgetConfig(
        pricing={("deepseek", "deepseek-chat"): ModelPrice("test_v1", Decimal("0.28"), Decimal("0.42"))},
    )
    guard = BudgetGuard(store, run_id="run_cache_1", config=cfg)
    res1 = guard.reserve_call(stage="PLAN", route="dsl", metadata=base_meta, estimated_input_tokens=1500)
    usage1 = guard.finalize_call(res1, metadata=meta_cached, status="succeeded")
    assert usage1.cached_input_tokens == 900

    res2 = guard.reserve_call(stage="NARRATE", route="dsl", metadata=base_meta, estimated_input_tokens=800)
    usage2 = guard.finalize_call(res2, metadata=meta_legacy, status="succeeded")
    assert usage2.cached_input_tokens == 0

    summary = store.get_run_model_usage("run_cache_1")
    assert summary["input_tokens"] == 1700
    assert summary["output_tokens"] == 420
    assert summary["cached_input_tokens"] == 900


def test_observability_kpis_percentiles_and_api_endpoints(tmp_path: Path):
    assert percentile([], 50) is None
    assert percentile([100.0], 95) == 100.0
    assert percentile([100.0, 200.0, 300.0, 400.0, 500.0], 50) == 300.0
    assert percentile([100.0, 200.0, 300.0, 400.0, 500.0], 95) == 480.0

    runtime = _make_stub_runtime(tmp_path)
    store = runtime.store
    s1 = store.create_or_get_session("sess_obs_1", title="Obs 1")
    s2 = store.create_or_get_session("sess_obs_2", title="Obs 2")
    now = datetime.now(UTC)

    # Write a trace file for r1
    tw = TraceWriter(runtime.logs_root, trace_id="tr_obs_1", run_id="r_obs_1")
    tw.write(
        state="SYNTHESIZE",
        event="terminal",
        status="completed",
        plan_retry_count=0,
        reason_code=None,
        route="dsl",
        verification_level="verified_dsl",
        started_at_utc=now.isoformat(),
        duration_ms=2500.0,
        model_ms=1400.0,
        container_triggered=False,
        image_digest=None,
        input_tokens=1000,
        output_tokens=200,
        cached_input_tokens=800,
        model_call_count=1,
        cost_usd=Decimal("0.0004"),
    )

    with sqlite3.connect(store.path) as conn:
        # r1: succeeded DSL in s1 (2.5s)
        conn.execute(
            """
            INSERT INTO runs (
                run_id, session_id, status, attempt, route, verification_level, outcome_kind,
                question, trace_path, created_at_utc, updated_at_utc, finished_at_utc
            ) VALUES (?, ?, 'SUCCEEDED', 1, 'dsl', 'verified_dsl', 'verified_answer', ?, ?, ?, ?, ?)
            """,
            (
                "r_obs_1",
                s1["session_id"],
                "按月统计净销售额",
                str(tw.path),
                (now - timedelta(seconds=10)).isoformat(),
                (now - timedelta(seconds=7, milliseconds=500)).isoformat(),
                (now - timedelta(seconds=7, milliseconds=500)).isoformat(),
            ),
        )
        # r2: succeeded investigation in s1 (12.0s)
        conn.execute(
            """
            INSERT INTO runs (
                run_id, session_id, status, attempt, route, verification_level, outcome_kind,
                question, created_at_utc, updated_at_utc, finished_at_utc
            ) VALUES (?, ?, 'SUCCEEDED', 1, 'dsl', 'verified_dsl', 'investigation', ?, ?, ?, ?)
            """,
            (
                "r_obs_2",
                s1["session_id"],
                "为什么Q1退款率升高？",
                (now - timedelta(seconds=30)).isoformat(),
                (now - timedelta(seconds=18)).isoformat(),
                (now - timedelta(seconds=18)).isoformat(),
            ),
        )
        # r3: failed run in s2 (4.0s)
        conn.execute(
            """
            INSERT INTO runs (
                run_id, session_id, status, attempt, route, error_code, error_hint,
                question, created_at_utc, updated_at_utc, finished_at_utc
            ) VALUES (?, ?, 'FAILED', 1, 'python', 'TIMEOUT', 'Timed out', ?, ?, ?, ?)
            """,
            (
                "r_obs_3",
                s2["session_id"],
                "复杂脚本",
                (now - timedelta(seconds=20)).isoformat(),
                (now - timedelta(seconds=16)).isoformat(),
                (now - timedelta(seconds=16)).isoformat(),
            ),
        )
        # Insert model usage for r1, r2
        conn.execute(
            """
            INSERT INTO model_usage (
                run_id, utc_day, stage, attempt, transport_retry, provider, model_alias,
                prompt_version, schema_version, pricing_version, usage_source,
                input_tokens, output_tokens, cached_input_tokens,
                input_tokens_observed, output_tokens_observed, cost_usd, billed, status, created_at_utc
            ) VALUES
                ('r_obs_1', '2026-12-06', 'PLAN', 1, 0, 'deepseek', 'deepseek-chat', 'v4', 'rfc', 'p1', 'provider', 1000, 200, 800, 1, 1, '0.0004', 1, 'succeeded', ?),
                ('r_obs_2', '2026-12-06', 'PLAN', 1, 0, 'deepseek', 'deepseek-chat', 'v4', 'rfc', 'p1', 'provider', 2000, 400, 1000, 1, 1, '0.0008', 1, 'succeeded', ?)
            """,
            (now.isoformat(), now.isoformat()),
        )

    ws = build_observability_summary(store, session_id=None, days=7, logs_root=runtime.logs_root)
    assert ws["runs"]["total"] == 3
    assert ws["runs"]["succeeded"] == 2
    assert ws["runs"]["failed"] == 1
    assert ws["runs"]["success_rate"] == 0.6667
    assert ws["runs"]["by_route"]["investigation"] == 1
    assert ws["runs"]["failures_by_code"] == {"TIMEOUT": 1}
    assert ws["runs"]["failures_by_category"] == {"timeout": 1}
    assert ws["tokens_and_cost"]["total_input_tokens"] == 3000
    assert ws["tokens_and_cost"]["total_cached_input_tokens"] == 1800
    assert ws["tokens_and_cost"]["prompt_cache_hit_rate"] == 0.6
    assert ws["latency_ms"]["overall"]["p50"] == 4000.0
    assert ws["latency_ms"]["investigation"]["p50"] == 12000.0

    # Verify HTTP API endpoints
    app = create_app(runtime=runtime, enable_rag=False, enable_mcp=False)
    with TestClient(app) as client:
        sess_res = client.get(
            "/api/observability/summary?scope=session&days=7",
            headers={"X-Session-Id": s1["session_id"]},
        )
        assert sess_res.status_code == 200
        sess_body = sess_res.json()
        assert sess_body["scope"]["mode"] == "session"
        assert sess_body["runs"]["total"] == 2
        assert sess_body["runs"]["success_rate"] == 1.0

        ws_res = client.get("/api/observability/summary?scope=workspace&days=7")
        assert ws_res.status_code == 200
        assert ws_res.json()["runs"]["total"] == 3

        trace_res = client.get("/api/runs/r_obs_1/trace", headers={"X-Session-Id": s1["session_id"]})
        assert trace_res.status_code == 200
        trace_body = trace_res.json()
        ms = trace_body["metrics_summary"]
        assert ms["cached_input_tokens"] == 800
        assert ms["cache_hit_rate"] == 0.8
        assert ms["model_ms"] == 1400.0
        assert trace_body["trace_records"][-1]["cached_input_tokens"] == 800

    # Verify per-run helper directly
    direct = summarize_run_telemetry(store, "r_obs_1", logs_root=runtime.logs_root)
    assert direct["stages"][0]["stage"] == "PLAN"
    assert direct["stages"][0]["cached_input_tokens"] == 800


def test_eval_dataset_and_scorecard_markdown_helpers(tmp_path: Path):
    csv_path = write_synthetic_eval_dataset(tmp_path / "eval.csv")
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 241  # header + 240 rows
    assert len(DEFAULT_EVAL_CASES) == 6

    sample_scorecard = {
        "schema_version": "datapilot_eval_v1",
        "mode": "live",
        "generated_at_utc": "2026-12-06T12:00:00+00:00",
        "provider": "openai_compatible",
        "model": "deepseek-chat",
        "total_wall_ms": 42000.0,
        "summary": {"total_cases": 6, "passed_cases": 6, "failed_cases": 0, "pass_rate": 1.0},
        "observability": {
            "tokens_and_cost": {
                "total_model_calls": 14,
                "total_input_tokens": 18000,
                "total_cached_input_tokens": 10800,
                "prompt_cache_hit_rate": 0.6,
                "total_cost_usd": 0.0042,
            },
            "latency_ms": {"overall": {"p50": 3500.0, "p95": 19500.0}},
        },
        "cases": [
            {
                "case_id": "date_trunc_monthly_trend",
                "category": "dsl_time_series",
                "passed": True,
                "duration_ms": 3400.0,
                "checks": {"run_succeeded": True, "used_date_trunc": True},
                "error": None,
            }
        ],
    }
    md = render_scorecard_markdown(sample_scorecard)
    assert "6/6 (100.0%)" in md
    assert "60.0%" in md
    assert "`date_trunc_monthly_trend`" in md


def test_observability_excludes_internal_investigation_substeps(tmp_path: Path):
    store = RunStore(tmp_path / "obs_substeps.sqlite")
    store.init_db()
    sess = store.create_or_get_session("sess_substeps", title="Substeps")
    now = datetime.now(UTC)
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            """
            INSERT INTO runs (
                run_id, session_id, status, attempt, outcome_kind, question,
                created_at_utc, updated_at_utc, finished_at_utc
            ) VALUES (?, ?, 'SUCCEEDED', 1, 'investigation', ?, ?, ?, ?)
            """,
            (
                "run_parent_inv",
                sess["session_id"],
                "why did refunds spike?",
                (now - timedelta(seconds=12)).isoformat(),
                now.isoformat(),
                now.isoformat(),
            ),
        )
        # Internal investigation step sub-runs (inv_*) must not pollute top-level KPIs or route counts.
        conn.execute(
            """
            INSERT INTO runs (
                run_id, session_id, status, attempt, question,
                created_at_utc, updated_at_utc, finished_at_utc
            ) VALUES (?, ?, 'SUCCEEDED', 1, ?, ?, ?, ?)
            """,
            (
                "inv_parent_inv_1",
                sess["session_id"],
                "step 1",
                (now - timedelta(milliseconds=480)).isoformat(),
                now.isoformat(),
                now.isoformat(),
            ),
        )
        # Bare internal sandbox profile runs (no question/route/outcome_kind) must also be excluded.
        conn.execute(
            """
            INSERT INTO runs (
                run_id, session_id, status, attempt,
                created_at_utc, updated_at_utc, finished_at_utc
            ) VALUES (?, ?, 'SUCCEEDED', 1, ?, ?, ?)
            """,
            (
                "0729941c30724d84a901",
                sess["session_id"],
                (now - timedelta(milliseconds=459)).isoformat(),
                now.isoformat(),
                now.isoformat(),
            ),
        )

    summary = build_observability_summary(store, session_id=sess["session_id"], days=7)
    assert summary["runs"]["total"] == 1
    assert summary["runs"]["succeeded"] == 1
    assert summary["runs"]["by_route"] == {"investigation": 1}
    assert [item["run_id"] for item in summary["recent_runs"]] == ["run_parent_inv"]
