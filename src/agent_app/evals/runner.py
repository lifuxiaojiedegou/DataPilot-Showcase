"""Live-LLM interactive agent evaluation runner and scorecard renderer."""

from __future__ import annotations

import asyncio
import csv
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
import json
from pathlib import Path
import shutil
import time
from typing import Any
from uuid import uuid4

from agent_app.api.mcp_server import build_mcp_server
from agent_app.api.publications import run_detail
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.llm import (
    LlmSettings,
    OpenAICompatibleClient,
    OpenAICompatibleCodegen,
    OpenAICompatiblePlanner,
    PostPublicationNarrator,
    build_budget_config,
    load_llm_settings,
)
from agent_app.observability import build_observability_summary, summarize_run_telemetry
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.profile_runner import run_profile_dataset
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.semantic import WorkspacePreferencesInput, get_preset_pack
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_dataset
from agent_app.synthesize.brief import render_run_brief

from .cases import DEFAULT_EVAL_CASES, EvalCaseResult, EvalCaseSpec, write_synthetic_eval_dataset

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _wait_for_run(runtime: InteractiveRuntime, session_id: str, run_id: str, *, timeout_sec: float = 180.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        run = runtime.store.get_run_for_session(run_id, session_id)
        if run["status"] != "RUNNING":
            return run_detail(runtime.store, run, None)
        time.sleep(0.25)
    raise TimeoutError(f"Run {run_id} did not finish within {timeout_sec:.0f}s")


def _extract_mcp_payload(raw: Any) -> dict[str, Any]:
    structured = getattr(raw, "structuredContent", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(raw, "content", None)
    if isinstance(content, list) and content:
        text = getattr(content[0], "text", None)
        if isinstance(text, str):
            return json.loads(text)
    if isinstance(raw, tuple) and len(raw) >= 2 and isinstance(raw[1], dict):
        return raw[1]
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list) and raw:
        first = raw[0]
        text = getattr(first, "text", None)
        if isinstance(text, str):
            return json.loads(text)
    raise ValueError(f"Unexpected MCP tool result shape: {type(raw).__name__}")


def _extract_plan_ops(detail: Mapping[str, Any]) -> list[str]:
    replay = detail.get("replay_summary")
    if isinstance(replay, Mapping):
        plan = replay.get("plan")
        if isinstance(plan, Mapping):
            steps = plan.get("steps")
            if isinstance(steps, list):
                return [str(s.get("op")) for s in steps if isinstance(s, Mapping) and s.get("op")]
    return []


def _extract_table_rows(store: RunStore, run_id: str) -> list[dict[str, Any]]:
    run = store.get_run(run_id)
    if run is None or not run["published_dir"]:
        return []
    pub_dir = Path(run["published_dir"])
    manifest_path = pub_dir / "result_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
        for tbl in manifest.get("tables") or []:
            tid = tbl.get("id")
            if not tid:
                continue
            for candidate in (pub_dir / f"{tid}.json", pub_dir / "tables" / f"{tid}.json", pub_dir / f"{tid}.csv"):
                if candidate.is_file():
                    if candidate.suffix == ".json":
                        payload = json.loads(candidate.read_text(encoding="utf-8"))
                        rows = payload.get("rows") if isinstance(payload, dict) else None
                        if isinstance(rows, list):
                            return rows
                    else:
                        with candidate.open("r", encoding="utf-8", newline="") as f:
                            return list(csv.DictReader(f))
    for art in store.list_artifacts(run_id):
        name = str(art["name"])
        art_path = pub_dir / name
        if not art_path.is_file():
            continue
        if name.endswith(".json") and name not in {"result_manifest.json", "replay.json"}:
            try:
                payload = json.loads(art_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
                return payload["rows"]
        elif name.endswith(".csv"):
            with art_path.open("r", encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))
    return []


def _setup_case_session(
    runtime: InteractiveRuntime,
    *,
    dataset_csv: Path,
    case: EvalCaseSpec,
) -> tuple[str, str, list[Any]]:
    session_id = f"eval_{case.case_id}_{uuid4().hex[:8]}"
    session = runtime.store.create_or_get_session(session_id, title=case.title)
    ingested = ingest_dataset(
        dataset_csv,
        runtime.store,
        runtime.inputs_root,
        session_id=session_id,
        dataset_id="sales",
    )
    run_profile_dataset(
        runtime.executor,
        runtime.store,
        runtime.image_id,
        session_id=session_id,
        dataset_id=ingested.dataset_id,
        dataset_version=ingested.version,
        inputs_root=runtime.inputs_root,
    )
    if case.preset_pack:
        pack = get_preset_pack(case.preset_pack)
        for metric in pack.metrics:
            runtime.store.upsert_session_metric(session_id, metric.metric_id, metric.model_dump(mode="json"))
    if case.preferences is not None:
        prefs = WorkspacePreferencesInput.model_validate(case.preferences)
        runtime.store.save_workspace_preferences(prefs.model_dump(mode="json"))
    else:
        default_prefs = WorkspacePreferencesInput()
        runtime.store.save_workspace_preferences(default_prefs.model_dump(mode="json"))
    return session_id, str(session["thread_id"]), [ingested]


def _run_single_case(runtime: InteractiveRuntime, dataset_csv: Path, case: EvalCaseSpec) -> EvalCaseResult:
    started = time.monotonic()
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    try:
        session_id, thread_id, dataset_records = _setup_case_session(
            runtime, dataset_csv=dataset_csv, case=case,
        )
        details["session_id"] = session_id

        if case.kind == "mcp_agent":
            server = build_mcp_server(
                get_runtime=lambda: runtime,
                get_inputs_root=lambda: runtime.inputs_root,
                include_agent_tools=True,
                streamable_http_path="/mcp/agent",
            )

            async def _exercise_mcp() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
                m_res = _extract_mcp_payload(await server.call_tool("list_session_metrics", {"session_id": session_id}))
                r_res = _extract_mcp_payload(
                    await server.call_tool(
                        "investigate_question",
                        {"session_id": session_id, "question": case.question, "dataset_ids": ["sales"]},
                    )
                )
                run_id = r_res.get("run_id")
                b_res: dict[str, Any] = {}
                if isinstance(run_id, str) and run_id:
                    b_res = _extract_mcp_payload(
                        await server.call_tool(
                            "export_run_brief",
                            {"session_id": session_id, "run_id": run_id, "format": "markdown"},
                        )
                    )
                return m_res, r_res, b_res

            m_res, r_res, b_res = asyncio.run(_exercise_mcp())
            run_id = str(r_res.get("run_id") or "")
            checks["mcp_list_metrics_ok"] = len(m_res.get("metrics") or []) >= 4 and "preferences" in m_res
            checks["mcp_investigate_question_ok"] = (
                r_res.get("status") == "SUCCEEDED" and r_res.get("verification_level") == "verified_dsl"
            )
            checks["mcp_export_brief_ok"] = (
                b_res.get("format") == "markdown"
                and isinstance(b_res.get("content"), str)
                and run_id in b_res["content"]
            )
            details["run_id"] = run_id
            if run_id:
                details["telemetry"] = summarize_run_telemetry(runtime.store, run_id, logs_root=runtime.logs_root)
            passed = all(checks.values())
            return EvalCaseResult(
                case_id=case.case_id,
                category=case.category,
                title=case.title,
                passed=passed,
                duration_ms=(time.monotonic() - started) * 1000.0,
                checks=checks,
                details=details,
            )

        handle = runtime.submit_run(
            session_id,
            thread_id,
            question=case.question,
            dataset_records=dataset_records,
            authorize_python=case.authorize_python,
        )
        detail = _wait_for_run(runtime, session_id, handle.run_id, timeout_sec=180.0)
        telemetry = summarize_run_telemetry(runtime.store, handle.run_id, logs_root=runtime.logs_root)
        details["run_id"] = handle.run_id
        details["status"] = detail.get("status")
        details["route"] = detail.get("route")
        details["outcome_kind"] = detail.get("outcome_kind")
        details["verification_level"] = detail.get("verification_level")
        details["telemetry"] = telemetry

        checks["run_succeeded"] = detail.get("status") == "SUCCEEDED"

        if case.case_id == "date_trunc_monthly_trend":
            ops = _extract_plan_ops(detail)
            rag_sources = (detail.get("basis_card") or {}).get("rag_sources") or []
            rows = _extract_table_rows(runtime.store, handle.run_id)
            details["plan_ops"] = ops
            details["rag_sources"] = rag_sources
            details["table_row_count"] = len(rows)
            checks["verified_dsl"] = detail.get("verification_level") == "verified_dsl"
            checks["used_date_trunc"] = "date_trunc" in ops
            checks["semantic_net_sales_cited"] = "semantic:biz.net_sales" in rag_sources
            checks["six_monthly_buckets"] = len(rows) == 6
        elif case.case_id == "semantic_layer_refund_rate":
            rag_sources = (detail.get("basis_card") or {}).get("rag_sources") or []
            rows = _extract_table_rows(runtime.store, handle.run_id)
            details["rag_sources"] = rag_sources
            details["table_row_count"] = len(rows)
            checks["verified_output"] = detail.get("verification_level") in {"verified_dsl", "sandbox_audited"}
            checks["semantic_refund_rate_cited"] = "semantic:biz.refund_rate" in rag_sources
            checks["has_verified_rows"] = len(rows) >= 2
        elif case.case_id == "preference_memory_injection":
            stored_prefs = runtime.store.get_workspace_preferences() or {}
            manifest = detail.get("manifest") or {}
            details["stored_preferences"] = stored_prefs
            checks["verified_dsl"] = detail.get("verification_level") == "verified_dsl"
            checks["preferences_persisted"] = stored_prefs.get("default_unit_scale") == "wan"
            checks["manifest_has_sha256"] = bool(manifest.get("plan_sha256"))
        elif case.case_id == "phase2_hybrid_investigation":
            inv = detail.get("investigation") or {}
            steps = inv.get("steps") or []
            rag_sources = inv.get("rag_sources") or []
            python_steps = [s for s in steps if s.get("route") == "python"]
            details["step_count"] = len(steps)
            details["rag_sources"] = rag_sources
            details["python_steps_executed"] = len(python_steps)
            checks["is_investigation"] = detail.get("outcome_kind") == "investigation"
            checks["multi_step_verified"] = (
                len(steps) >= 2 and sum(1 for s in steps if s.get("status") == "completed") >= 2
            )
            checks["semantic_definition_cited"] = any(str(s).startswith("semantic:") for s in rag_sources)
            checks["hitl_blocks_unauthorized_python"] = len(python_steps) == 0
            checks["has_grounded_findings"] = bool(inv.get("headline")) and bool(inv.get("findings"))
        elif case.case_id == "brief_export_audit":
            run_row = runtime.store.get_run_for_session(handle.run_id, session_id)
            _, _, md_content = render_run_brief(runtime.store, run_row, fmt="markdown")
            _, _, html_content = render_run_brief(runtime.store, run_row, fmt="html")
            checks["verified_dsl"] = detail.get("verification_level") == "verified_dsl"
            checks["markdown_has_run_and_hash"] = (
                handle.run_id in md_content and "SHA-256" in md_content.upper()
            )
            checks["html_offline_self_contained"] = (
                "<!DOCTYPE html>" in html_content
                and "<script src=" not in html_content.lower()
                and "<link href=\"http" not in html_content.lower()
            )
            details["markdown_bytes"] = len(md_content.encode("utf-8"))
            details["html_bytes"] = len(html_content.encode("utf-8"))

        passed = all(checks.values())
        return EvalCaseResult(
            case_id=case.case_id,
            category=case.category,
            title=case.title,
            passed=passed,
            duration_ms=(time.monotonic() - started) * 1000.0,
            checks=checks,
            details=details,
            error=detail.get("error_hint") if not passed and detail.get("status") != "SUCCEEDED" else None,
        )
    except Exception as exc:
        return EvalCaseResult(
            case_id=case.case_id,
            category=case.category,
            title=case.title,
            passed=False,
            duration_ms=(time.monotonic() - started) * 1000.0,
            checks=checks,
            details=details,
            error=f"{type(exc).__name__}: {exc}",
        )


def run_live_eval_suite(
    *,
    case_ids: Sequence[str] | None = None,
    workspace_root: Path | None = None,
    keep_workspace: bool = False,
    llm_settings: LlmSettings | None = None,
) -> dict[str, Any]:
    """Run the interactive Agent evaluation suite against live LLM + locked Docker sandbox."""
    settings = llm_settings if llm_settings is not None else load_llm_settings()
    if not settings.enabled:
        raise RuntimeError(
            "Live LLM is required for interactive agent evals. "
            "Configure AGENT_LLM_ENABLED=true and AGENT_LLM_API_KEY in .env or environment."
        )

    selected = list(DEFAULT_EVAL_CASES)
    if case_ids:
        wanted = {cid.strip() for cid in case_ids if cid.strip()}
        selected = [c for c in DEFAULT_EVAL_CASES if c.case_id in wanted]
        unknown = wanted - {c.case_id for c in selected}
        if unknown:
            raise ValueError(f"Unknown eval case IDs: {', '.join(sorted(unknown))}")
    if not selected:
        raise ValueError("No eval cases selected")

    run_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = (
        Path(workspace_root).resolve()
        if workspace_root is not None
        else (_REPO_ROOT / "tmp" / f"eval_interactive_{run_stamp}_{uuid4().hex[:6]}").resolve()
    )
    root.mkdir(parents=True, exist_ok=True)
    dataset_csv = write_synthetic_eval_dataset(root / "eval_omnichannel_sales.csv")

    started_wall = time.monotonic()
    store = RunStore(root / "db.sqlite")
    store.init_db()
    dclient = docker_client()
    llm_client = OpenAICompatibleClient(settings)
    executor: SandboxExecutor | None = None
    runtime: InteractiveRuntime | None = None
    results: list[EvalCaseResult] = []
    obs_summary: dict[str, Any] = {}

    try:
        image = resolve_trusted_image(dclient)
        executor = SandboxExecutor(dclient, store, root / "staging", lock_path=root / ".sandbox.lock")
        runtime = InteractiveRuntime(
            executor=executor,
            store=store,
            image_id=image.id,
            checkpoint_db_path=root / "checkpoints.sqlite",
            published_root=root / "published",
            logs_root=root / "logs",
            inputs_root=root / "inputs",
            planner=OpenAICompatiblePlanner(llm_client, settings),
            codegen=OpenAICompatibleCodegen(llm_client, settings),
            narrator=PostPublicationNarrator(llm_client, settings) if settings.narrate else None,
            budget_config=build_budget_config(settings),
            rag_retriever=None,
        )
        runtime.startup()

        for case in selected:
            results.append(_run_single_case(runtime, dataset_csv, case))

        obs_summary = build_observability_summary(store, session_id=None, days=0, recent_limit=50, logs_root=root / "logs")
    finally:
        if runtime is not None:
            runtime.close()
        if executor is not None:
            executor.close()
        llm_client.close()
        dclient.close()
        if not keep_workspace:
            shutil.rmtree(root, ignore_errors=True)

    passed_count = sum(1 for r in results if r.passed)
    total_count = len(results)
    scorecard = {
        "schema_version": "datapilot_eval_v1",
        "mode": "live",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "provider": settings.provider_name,
        "model": settings.model,
        "total_wall_ms": round((time.monotonic() - started_wall) * 1000.0, 1),
        "summary": {
            "total_cases": total_count,
            "passed_cases": passed_count,
            "failed_cases": total_count - passed_count,
            "pass_rate": round(passed_count / total_count, 4) if total_count else 0.0,
        },
        "observability": obs_summary,
        "cases": [r.to_dict() for r in results],
    }
    return scorecard


def render_scorecard_markdown(scorecard: Mapping[str, Any]) -> str:
    """Format a live eval scorecard as a concise Markdown report."""
    summary = scorecard.get("summary") or {}
    obs = scorecard.get("observability") or {}
    tok = obs.get("tokens_and_cost") or {}
    lat = (obs.get("latency_ms") or {}).get("overall") or {}

    pass_rate = float(summary.get("pass_rate") or 0.0) * 100.0
    cache_rate = tok.get("prompt_cache_hit_rate")
    cache_str = f"{float(cache_rate) * 100.0:.1f}%" if cache_rate is not None else "—"
    p50 = lat.get("p50")
    p95 = lat.get("p95")
    p50_str = f"{float(p50) / 1000.0:.2f}s" if p50 is not None else "—"
    p95_str = f"{float(p95) / 1000.0:.2f}s" if p95 is not None else "—"

    lines = [
        "# DataPilot Live-LLM Interactive Agent Eval Scorecard",
        "",
        f"- **Generated (UTC)**: `{scorecard.get('generated_at_utc', '')}`",
        f"- **Provider / Model**: `{scorecard.get('provider', '')}` / `{scorecard.get('model', '')}`",
        f"- **Pass Rate**: **{summary.get('passed_cases', 0)}/{summary.get('total_cases', 0)} ({pass_rate:.1f}%)**",
        f"- **Prompt Cache Hit Rate**: **{cache_str}** "
        f"({tok.get('total_cached_input_tokens', 0):,} / {tok.get('total_input_tokens', 0):,} input tokens)",
        f"- **Latency (P50 / P95)**: **{p50_str} / {p95_str}** (wall total: {float(scorecard.get('total_wall_ms', 0.0)) / 1000.0:.1f}s)",
        f"- **Model Calls & Cost**: {tok.get('total_model_calls', 0)} calls · `${float(tok.get('total_cost_usd', 0.0)):.6f}`",
        "",
        "## Case Breakdown",
        "",
        "| Case ID | Category | Status | Duration | Failed Checks |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]
    for case in scorecard.get("cases") or []:
        checks = case.get("checks") or {}
        failed_checks = [k for k, v in checks.items() if not v]
        if case.get("error"):
            failed_checks.append(f"error={case['error']}")
        status = "PASS" if case.get("passed") else "FAIL"
        dur = f"{float(case.get('duration_ms', 0.0)) / 1000.0:.2f}s"
        lines.append(
            f"| `{case.get('case_id')}` | `{case.get('category')}` | **{status}** | {dur} | "
            f"{', '.join(failed_checks) if failed_checks else '—'} |"
        )
    lines.append("")
    return "\n".join(lines)
