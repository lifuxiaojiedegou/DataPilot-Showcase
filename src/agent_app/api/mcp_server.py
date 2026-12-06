"""Standard MCP Server (mcp==1.26.0) mounted on FastAPI Streamable HTTP (RFC §1 & §7)."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from sqlite3 import Row
from time import monotonic
from typing import Any
from uuid import uuid4

from fastapi.concurrency import run_in_threadpool
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.server import Settings as FastMCPSettings
from mcp.types import CallToolResult, TextContent
from pydantic import ValidationError

from agent_app.dsl.validator import PlanValidationError, validate_plan
from agent_app.graph.trace import TraceWriter
from agent_app.interactive.runtime import ExecutionSlotBusyError, InteractiveRuntime
from agent_app.runtime_core.metrics import (
    DSL_ENGINE_VERSION,
    METRIC_REGISTRY,
    list_financial_metrics as registry_list_financial_metrics,
    metric_output_kind,
)
from agent_app.sandbox.dsl_runner import run_dsl_plan
from agent_app.sandbox.executor import (
    PUBLICATION_REVOCATION_PREFIX,
    SandboxInfraError,
    SandboxRunnerError,
    write_publication_revocation_marker,
)
from agent_app.sandbox.profile_runner import run_profile_dataset
from agent_app.schemas import (
    Calendar,
    Context,
    Dataset,
    Filter,
    MetricCall,
    Options,
    OutputSpec,
    PlanOut,
    ProfileOut,
    ResultField,
    RiskFree,
    SortKey,
    Step,
)
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord, IntakeError
from agent_app.synthesize.brief import BriefFormat, render_run_brief
from agent_app.synthesize.templates import synthesize_answer
from agent_app.verify.verifier import VerificationError, VerifiedBundle, verify_and_publish

_LOG = logging.getLogger(__name__)


class _ToolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _safe_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, _ToolError):
        return exc.code, str(exc)
    if isinstance(exc, ExecutionSlotBusyError):
        return "EXECUTION_SLOT_BUSY", "Another run is currently executing"
    if isinstance(exc, (IntakeError, PlanValidationError, SandboxRunnerError, SandboxInfraError, VerificationError)):
        if exc.code == "POLICY_DENIED":
            return "POLICY_DENIED", "Operation denied by the execution policy"
        if exc.code in {"INPUT_INVALID", "TYPE_ERROR"}:
            return "INPUT_INVALID", "Dataset or metric inputs are invalid"
        if exc.code == "SCHEMA_INVALID" or isinstance(exc, (PlanValidationError, VerificationError)) and exc.code not in {
            "INFRA_ERROR", "TIMEOUT", "BUDGET_EXHAUSTED",
        }:
            return "SCHEMA_INVALID", "Dataset or result does not match the required schema"
    return "INFRA_ERROR", "Interactive runtime, sandbox, or publication storage is unavailable"


def _tool_result(payload: dict[str, Any], *, error: bool = False) -> CallToolResult:
    return CallToolResult(
        isError=error,
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structuredContent=payload,
    )


async def _run_tool(work: Callable[..., CallToolResult], *args, **kwargs) -> CallToolResult:
    try:
        return await run_in_threadpool(work, *args, **kwargs)
    except Exception as exc:
        code, message = _safe_error(exc)
        if code == "INFRA_ERROR":
            _LOG.exception("MCP tool execution failed")
        return _tool_result({"code": code, "message": message}, error=True)


def _authorized_session(runtime: InteractiveRuntime, session_id: str) -> Row:
    if not runtime.ready:
        raise _ToolError("INFRA_ERROR", "Interactive runtime is unavailable")
    session = runtime.store.get_session(session_id)
    if session is None:
        raise _ToolError("NOT_FOUND", "Session was not found")
    return session


def _authorized_dataset(runtime: InteractiveRuntime, session_id: str, dataset_id: str) -> tuple[Row, Row]:
    session = _authorized_session(runtime, session_id)
    try:
        return session, runtime.store.get_dataset_for_session(session_id, dataset_id)
    except PermissionError as exc:
        raise _ToolError("POLICY_DENIED", "Dataset belongs to another session") from exc
    except LookupError as exc:
        raise _ToolError("NOT_FOUND", "Dataset was not found") from exc


def _sandbox_clean(runtime: InteractiveRuntime, cleanup_confirmed: bool) -> bool:
    admission_open = getattr(runtime.executor, "admission_open", True)
    return cleanup_confirmed and admission_open


def _rollback_metric(
    store: RunStore, run_id: str, bundle: VerifiedBundle | None, *, clean: bool, code: str, message: str,
) -> None:
    run = store.get_run(run_id)
    if run is None:
        return
    attempt = run["attempt"]
    status = run["status"]
    if status == "SUCCEEDED":
        # A storage exception can surface after SQLite has committed.
        try:
            store.revoke_run_artifacts(run_id, code, message, expected_attempt=attempt)
        except Exception:
            if bundle is not None:
                marker = bundle.published_dir.parent / f"{PUBLICATION_REVOCATION_PREFIX}{run_id}"
                write_publication_revocation_marker(marker, run_id, bundle.published_dir)
                with suppress(FileNotFoundError):
                    shutil.rmtree(bundle.published_dir)
            raise
        status = "FAILED"
    if clean:
        store.record_terminal_failure(run_id, attempt=attempt, error_code=code, error_hint=message)
    else:
        store.update_run_outcome(
            run_id, "INTERRUPTED", "INTERRUPTED", message,
            expected_status=status, expected_attempt=attempt,
        )
    if run["published_dir"]:
        directory = bundle.published_dir if bundle is not None else Path(run["published_dir"])
        with suppress(FileNotFoundError):
            shutil.rmtree(directory)
        store.clear_publication_dir(run_id, expected_attempt=attempt)


_ENTITY_COLUMNS = {
    "asset_id", "company_id", "security_id", "fund_id", "ticker", "symbol",
    "instrument_id", "entity_id", "account_id", "product_id",
}
_PERIOD_COLUMNS = {"date", "period", "period_end", "period_date", "report_date", "as_of_date"}
_RESULT_TYPES = {"integer": "integer", "decimal": "decimal", "boolean": "boolean"}


def _resolve_column_id(profile: ProfileOut, name: str) -> str:
    by_id = {col.id: col.id for col in profile.columns}
    if name in by_id:
        return name
    folded = name.strip().casefold()
    matches = [col.id for col in profile.columns if col.label.strip().casefold() == folded]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Column '{name}' is not present or ambiguous in dataset '{profile.dataset_id}'")


def _unique_step_id(base: str, used_ids: set[str]) -> str:
    step_id = base
    suffix = 2
    while step_id in used_ids:
        step_id = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(step_id)
    return step_id


def _build_metric_plan(
    *,
    dataset_id: str,
    profile: ProfileOut,
    metric_name: str,
    fields: list[str],
    date_column: str | None = None,
    group_by: list[str] | None = None,
    filters: list[dict[str, Any]] | None = None,
    frequency: str | None = None,
    periods_per_year: int | None = None,
    risk_free: dict[str, Any] | None = None,
    auxiliary_outputs: list[str] | None = None,
) -> PlanOut:
    spec = METRIC_REGISTRY.get(metric_name)
    if spec is None:
        raise PermissionError(f"Metric '{metric_name}' is not registered in the audited metric registry")
    if not fields:
        raise ValueError("At least one metric field must be provided")

    columns = {col.id: col for col in profile.columns}
    resolved_fields = [_resolve_column_id(profile, f) for f in fields]
    resolved_date = _resolve_column_id(profile, date_column) if date_column else None
    if resolved_date is not None and columns[resolved_date].kind != "date":
        raise ValueError("date_column must reference a profiled date column")
    resolved_group = [_resolve_column_id(profile, g) for g in (group_by or ())]
    resolved_rf = None
    if risk_free is not None:
        rf_copy = dict(risk_free)
        if rf_copy.get("column"):
            rf_copy["column"] = _resolve_column_id(profile, str(rf_copy["column"]))
        resolved_rf = RiskFree.model_validate(rf_copy)

    parsed_filters = []
    for raw_filter in filters or ():
        if "column_id" not in raw_filter or "operator" not in raw_filter:
            raise ValueError("Each filter requires column_id and operator")
        item = {**raw_filter, "column_id": _resolve_column_id(profile, str(raw_filter["column_id"]))}
        parsed_filters.append(Filter.model_validate(item))

    if not resolved_group:
        excluded = {*resolved_fields, resolved_date, resolved_rf.column if resolved_rf is not None else None}
        excluded.update(item.column_id for item in parsed_filters if item.operator == "eq")
        resolved_group = [
            col.id for col in profile.columns
            if col.id not in excluded
            and ({col.id.casefold(), col.label.strip().casefold()} & _ENTITY_COLUMNS)
        ]

    steps: list[Step] = []
    used_ids = {dataset_id}
    source_step = dataset_id
    if parsed_filters:
        filter_step = _unique_step_id("s_filter", used_ids)
        steps.append(
            Step(
                id=filter_step,
                op="filter",
                inputs=[source_step],
                columns=[],
                options=Options(filters=parsed_filters),
            )
        )
        source_step = filter_step

    aux_names = list(auxiliary_outputs or ())
    if not aux_names and spec.min_aux > 0:
        aux_names = [f"aux_{i + 1}" for i in range(spec.min_aux)]

    call_kwargs: dict[str, Any] = {
        "output": metric_name,
        "name": metric_name,
        "fields": resolved_fields,
        "auxiliary_outputs": aux_names,
    }
    if frequency is not None:
        call_kwargs["frequency"] = frequency
    if periods_per_year is not None:
        call_kwargs["periods_per_year"] = periods_per_year
    if resolved_rf is not None:
        call_kwargs["risk_free"] = resolved_rf
    metric_call = MetricCall.model_validate(call_kwargs)

    metric_opts: dict[str, Any] = {"metrics": [metric_call]}
    if resolved_date is not None and spec.requires_date_column:
        metric_opts["date_column"] = resolved_date
    if spec.requires_calendar:
        if resolved_date is None:
            raise ValueError(f"Metric '{metric_name}' requires date_column")
        metric_opts["calendar"] = Calendar(source_step=dataset_id, date_column=resolved_date)
    if resolved_group and spec.allows_group_by:
        metric_opts["group_by"] = resolved_group

    key_cols = list(resolved_group)
    if spec.mode == "row":
        period_col = resolved_date or next((
            col.id for col in profile.columns
            if col.id not in key_cols and col.kind != "unknown"
            and (col.kind == "date" or col.label.strip().casefold() in _PERIOD_COLUMNS)
        ), None)
        if period_col is not None and period_col not in key_cols:
            key_cols.append(period_col)
        if not key_cols:
            known_columns = [col for col in profile.columns if col.kind != "unknown"]
            identifier = next((
                col.id for col in known_columns
                if col.label.strip().casefold() == "id" or col.label.strip().casefold().endswith("_id")
            ), None)
            key_cols.append(identifier or next(
                (col.id for col in known_columns if col.id not in resolved_fields), resolved_fields[0],
            ))
    if len(key_cols) > 4:
        raise ValueError("Metric results support up to four key columns. Specify a narrower group_by or filter")

    metric_step = _unique_step_id("s_metric", used_ids)
    steps.append(
        Step(
            id=metric_step,
            op="metric",
            inputs=[source_step],
            columns=key_cols if spec.mode == "row" else [],
            options=Options(**metric_opts),
        )
    )

    result_fields = [
        ResultField(
            field=col_id, source_field=col_id, type=_RESULT_TYPES.get(columns[col_id].kind, "string"),
            unit=None, nullable=columns[col_id].nullable,
        )
        for col_id in key_cols
    ]
    output_kind = metric_output_kind(metric_name, (columns[col_id].kind for col_id in resolved_fields))
    result_fields.append(
        ResultField(field=metric_name, source_field=metric_name, type=_RESULT_TYPES[output_kind], unit=None, nullable=True)
    )
    for idx, aux in enumerate(aux_names):
        kind = spec.aux_kinds[idx] if idx < len(spec.aux_kinds) else "string"
        result_fields.append(
            ResultField(field=aux, source_field=aux, type=_RESULT_TYPES.get(kind, "string"), unit=None, nullable=True)
        )

    output_spec = OutputSpec(
        kind="table" if key_cols else "scalar",
        source=metric_step,
        fields=result_fields,
        key_columns=key_cols,
        order_by=[SortKey(column_id=col, direction="asc") for col in key_cols],
        chart=None,
    )

    return PlanOut(route="dsl", steps=steps, result=output_spec, boundary=None)


def build_mcp_server(
    *,
    get_runtime: Callable[[], InteractiveRuntime],
    get_inputs_root: Callable[[], Path],
    include_agent_tools: bool = False,
    streamable_http_path: str = "/mcp",
) -> FastMCP:
    """Create the loopback FastMCP server exposing the RFC §7 tools (and optional Agent tools)."""
    # Prevent FastMCP's pydantic-settings from auto-reading a repository root .env file.
    FastMCPSettings.model_config["env_file"] = None
    mcp = FastMCP(
        "agent-research",
        host="127.0.0.1",
        port=8000,
        streamable_http_path=streamable_http_path,
    )

    @mcp.tool(
        name="list_financial_metrics",
        description="List all audited financial metrics, versions, parameters, tolerances, and failure reasons.",
    )
    def list_financial_metrics_tool() -> dict[str, Any]:
        return {
            "engine_version": DSL_ENGINE_VERSION,
            "metrics": registry_list_financial_metrics(),
        }

    @mcp.tool(
        name="profile_dataset",
        description="Profile an authorized dataset inside the shared single-run sandbox slot.",
    )
    async def profile_dataset_tool(session_id: str, dataset_id: str) -> CallToolResult:
        return await _run_tool(profile_dataset, session_id, dataset_id)

    def profile_dataset(session_id: str, dataset_id: str) -> CallToolResult:
        runtime = get_runtime()
        _, row = _authorized_dataset(runtime, session_id, dataset_id)
        lease = runtime.execution_slot.try_acquire(f"mcp_profile_{uuid4().hex}", "mcp_profile")
        cleanup_confirmed = True
        try:
            result = run_profile_dataset(
                runtime.executor,
                runtime.store,
                runtime.image_id,
                session_id=session_id,
                dataset_id=dataset_id,
                dataset_version=row["version"],
                inputs_root=get_inputs_root(),
            )
            cleanup_confirmed = _sandbox_clean(runtime, not result.container_triggered or result.cleanup_confirmed)
            if not cleanup_confirmed:
                raise RuntimeError("Sandbox cleanup could not be confirmed")
            return _tool_result({
                "session_id": session_id,
                "dataset_id": dataset_id,
                "version": row["version"],
                "sha256": row["sha256"],
                "profile": result.profile.model_dump(mode="json"),
            })
        except (SandboxRunnerError, SandboxInfraError) as exc:
            cleanup_confirmed = _sandbox_clean(
                runtime, not exc.container_triggered or getattr(exc, "cleanup_confirmed", False),
            )
            if not cleanup_confirmed:
                raise _ToolError("INFRA_ERROR", "Sandbox cleanup could not be confirmed") from exc
            raise
        finally:
            runtime.finish_profile(lease, cleanup_confirmed=_sandbox_clean(runtime, cleanup_confirmed))

    @mcp.tool(
        name="run_dsl_metric",
        description="Execute an audited financial DSL metric on an authorized dataset and return verified evidence.",
    )
    async def run_dsl_metric_tool(
        session_id: str,
        dataset_id: str,
        metric_name: str,
        fields: list[str],
        date_column: str | None = None,
        group_by: list[str] | None = None,
        filters: list[dict[str, Any]] | None = None,
        frequency: str | None = None,
        periods_per_year: int | None = None,
        risk_free: dict[str, Any] | None = None,
        auxiliary_outputs: list[str] | None = None,
    ) -> CallToolResult:
        return await _run_tool(
            run_dsl_metric, session_id, dataset_id, metric_name, fields,
            date_column=date_column, group_by=group_by, filters=filters, frequency=frequency,
            periods_per_year=periods_per_year, risk_free=risk_free, auxiliary_outputs=auxiliary_outputs,
        )

    def run_dsl_metric(
        session_id: str, dataset_id: str, metric_name: str, fields: list[str], **plan_options: Any,
    ) -> CallToolResult:
        runtime = get_runtime()
        session, row = _authorized_dataset(runtime, session_id, dataset_id)
        if metric_name not in METRIC_REGISTRY:
            raise _ToolError("POLICY_DENIED", "Metric is not registered in the audited metric registry")
        store = runtime.store
        run_id = f"run_{uuid4().hex}"
        lease = runtime.execution_slot.try_acquire(run_id, "mcp_metric")
        started_at = datetime.now(timezone.utc).isoformat()
        started = monotonic()
        trace = None
        bundle = None
        created = False
        cleanup_confirmed = True
        container_triggered = False
        state = "PROFILE"

        def write_terminal(*, code=None, verification_level=None):
            if trace is not None:
                trace.write(
                    state=state, event="terminal", status="failed" if code else "completed",
                    plan_retry_count=0, reason_code=code, route="dsl", verification_level=verification_level,
                    started_at_utc=started_at, duration_ms=(monotonic() - started) * 1000,
                    container_triggered=container_triggered, image_digest=runtime.image_id if container_triggered else None,
                    cleanup_confirmed=cleanup_confirmed,
                )

        try:
            trace = TraceWriter(runtime.logs_root, trace_id=f"trace_{uuid4().hex}", run_id=run_id)
            # The DSL runner attaches sandbox staging to this row using the same run ID.
            store.create_run(
                run_id, session_id=session_id, thread_id=session["thread_id"],
                question=f"MCP {metric_name}({', '.join(fields)}) on {dataset_id}",
                dataset_ids=[dataset_id], route="dsl",
            )
            created = True
            profile_res = run_profile_dataset(
                runtime.executor,
                store,
                runtime.image_id,
                session_id=session_id,
                dataset_id=dataset_id,
                dataset_version=row["version"],
                inputs_root=get_inputs_root(),
            )
            container_triggered = profile_res.container_triggered
            cleanup_confirmed = _sandbox_clean(runtime, not container_triggered or profile_res.cleanup_confirmed)
            if not cleanup_confirmed:
                raise RuntimeError("Profile sandbox cleanup could not be confirmed")

            profile = profile_res.profile
            record = DatasetRecord(
                dataset=Dataset(
                    id=row["dataset_id"],
                    sha256=row["sha256"],
                    sheet=row["sheet"],
                    parser_profile_id=row["parser_profile_id"],
                    header_row=row["header_row"],
                    text_columns=json.loads(row["text_columns_json"]),
                    published_at_column=row["published_at_column"],
                ),
                version=row["version"],
                stored_path=Path(row["stored_path"]),
                byte_size=row["byte_size"],
            )
            ctx = Context(
                run_id=run_id,
                datasets=[record.dataset],
                policy_id="m1",
                remaining_ms=60_000,
                plan_retry_count=0,
                heal_count=0,
            )
            state = "PLAN"
            try:
                plan = _build_metric_plan(
                    dataset_id=dataset_id, profile=profile, metric_name=metric_name, fields=fields, **plan_options,
                )
            except ValidationError as exc:
                raise _ToolError("INPUT_INVALID", "Metric options do not match the input schema") from exc
            except ValueError as exc:
                raise _ToolError("INPUT_INVALID", str(exc)) from exc
            validated = validate_plan(plan, ctx=ctx, profiles={dataset_id: profile})
            state = "DSL_RUN"
            dsl_outcome = run_dsl_plan(
                runtime.executor,
                store,
                runtime.image_id,
                session_id=session_id,
                ctx=ctx,
                validated=validated,
                profiles={dataset_id: profile},
                inputs_root=get_inputs_root(),
            )
            container_triggered = container_triggered or dsl_outcome.container_id is not None
            cleanup_confirmed = _sandbox_clean(
                runtime, cleanup_confirmed and (dsl_outcome.container_id is None or dsl_outcome.cleanup_confirmed),
            )
            if not cleanup_confirmed:
                raise RuntimeError("DSL sandbox cleanup could not be confirmed")

            state = "VERIFY"
            bundle = verify_and_publish(
                dsl_outcome,
                validated=validated,
                dataset_records=[record],
                published_root=runtime.published_root,
                store=store,
                commit_publication=False,
            )
            state = "SYNTHESIZE"
            answer = synthesize_answer(bundle)
            evidence_refs = [
                ref.model_dump(mode="json")
                for block in (answer.blocks if hasattr(answer, "blocks") else [])
                for ref in block.evidence
            ]
            response = _tool_result({
                "run_id": run_id,
                "verification_level": bundle.published.verification_level,
                "metric_name": metric_name,
                "engine_version": DSL_ENGINE_VERSION,
                "result_id": bundle.published.result_id,
                "result_sha256": bundle.published.result_sha256,
                "basis_card": bundle.published.basis_card.model_dump(mode="json"),
                "metrics": [m.model_dump(mode="json") for m in bundle.manifest.metrics],
                "table": bundle.table_data,
                "evidence": evidence_refs,
                "answer": answer.model_dump(mode="json"),
            })
            assert bundle.pending_artifacts is not None
            store.publish_run_artifacts(
                run_id, bundle.pending_artifacts, expected_attempt=bundle.publication_attempt,
                route="dsl", verification_level=bundle.published.verification_level,
                outcome_kind=answer.outcome.status if hasattr(answer, "outcome") else answer.status,
                answer_json=answer.model_dump_json(), trace_path=trace.path,
            )
            write_terminal(verification_level=bundle.published.verification_level)
            return response
        except Exception as exc:
            if isinstance(exc, (SandboxRunnerError, SandboxInfraError)):
                container_triggered = container_triggered or exc.container_triggered
                cleanup_confirmed = cleanup_confirmed and (
                    not exc.container_triggered or getattr(exc, "cleanup_confirmed", False)
                )
            cleanup_confirmed = _sandbox_clean(runtime, cleanup_confirmed)
            code, message = _safe_error(exc)
            if not cleanup_confirmed:
                code, message = "INFRA_ERROR", "Sandbox cleanup could not be confirmed"
            try:
                if created:
                    _rollback_metric(store, run_id, bundle, clean=cleanup_confirmed, code=code, message=message)
            except Exception:
                cleanup_confirmed = False
                raise
            finally:
                write_terminal(code=code if cleanup_confirmed else "INTERRUPTED")
                if created and trace is not None:
                    store.update_run_metadata(run_id, trace_path=trace.path)
            if code == "INFRA_ERROR":
                raise _ToolError(code, message) from exc
            raise
        finally:
            runtime.finish_profile(lease, cleanup_confirmed=_sandbox_clean(runtime, cleanup_confirmed))

    if include_agent_tools:
        from agent_app.api.publications import run_detail

        @mcp.tool(
            name="list_session_metrics",
            description="List business semantic metric definitions for a session along with workspace preferences.",
        )
        async def list_session_metrics_tool(session_id: str) -> CallToolResult:
            return await _run_tool(list_session_metrics_impl, session_id)

        def list_session_metrics_impl(session_id: str) -> CallToolResult:
            runtime = get_runtime()
            _authorized_session(runtime, session_id)
            return _tool_result({
                "session_id": session_id,
                "metrics": [m.model_dump(mode="json") for m in runtime.list_session_metrics(session_id)],
                "preferences": runtime.get_workspace_preferences().model_dump(mode="json"),
            })

        @mcp.tool(
            name="run_verified_dsl",
            description=(
                "Execute any validated audited DSL plan (including filter, date_trunc, aggregate, sort, "
                "period_shift, align, and financial metrics) inside the locked sandbox and return verified_dsl evidence."
            ),
        )
        async def run_verified_dsl_tool(
            session_id: str,
            plan: dict[str, Any],
            question: str | None = None,
        ) -> CallToolResult:
            return await _run_tool(run_verified_dsl_impl, session_id, plan, question)

        def run_verified_dsl_impl(
            session_id: str, plan_payload: dict[str, Any], question: str | None,
        ) -> CallToolResult:
            runtime = get_runtime()
            session = _authorized_session(runtime, session_id)
            try:
                parsed_plan = PlanOut.model_validate(plan_payload)
            except ValidationError as exc:
                raise _ToolError("SCHEMA_INVALID", "DSL plan does not match the audited PlanOut schema") from exc
            step_ids = {step.id for step in parsed_plan.steps}
            dataset_ids: list[str] = []
            for step in parsed_plan.steps:
                for inp in step.inputs:
                    if inp not in step_ids and inp not in dataset_ids:
                        dataset_ids.append(inp)
            if not dataset_ids:
                raise _ToolError("SCHEMA_INVALID", "DSL plan must reference at least one authorized dataset")
            rows = [_authorized_dataset(runtime, session_id, ds_id)[1] for ds_id in dataset_ids]
            store = runtime.store
            run_id = f"run_{uuid4().hex}"
            lease = runtime.execution_slot.try_acquire(run_id, "mcp_dsl")
            started_at = datetime.now(timezone.utc).isoformat()
            started = monotonic()
            state = "PROFILE"
            created = False
            container_triggered = False
            cleanup_confirmed = True
            bundle: VerifiedBundle | None = None
            trace: TraceWriter | None = None

            def write_terminal(*, verification_level: str | None = None, code: str | None = None) -> None:
                if trace is None:
                    return
                trace.write(
                    state=state, event="terminal", status="ok" if code is None else "failed",
                    verification_level=verification_level, plan_retry_count=0, reason_code=code, route="dsl",
                    started_at_utc=started_at, duration_ms=max(0, int((monotonic() - started) * 1000)),
                    container_triggered=container_triggered, image_digest=runtime.image_id, model_call_count=0,
                )

            try:
                trace = TraceWriter(runtime.logs_root, trace_id=f"trace_{uuid4().hex}", run_id=run_id)
                store.create_run(
                    run_id, session_id=session_id, thread_id=session["thread_id"],
                    question=(question or f"MCP DSL ({', '.join(dataset_ids)})")[:2000],
                    dataset_ids=dataset_ids, route="dsl",
                )
                created = True
                profiles: dict[str, ProfileOut] = {}
                records: list[DatasetRecord] = []
                for row in rows:
                    ds_id = row["dataset_id"]
                    prof = run_profile_dataset(
                        runtime.executor, store, runtime.image_id, session_id=session_id,
                        dataset_id=ds_id, dataset_version=row["version"], inputs_root=get_inputs_root(),
                    )
                    container_triggered = container_triggered or prof.container_triggered
                    cleanup_confirmed = _sandbox_clean(
                        runtime, cleanup_confirmed and (not prof.container_triggered or prof.cleanup_confirmed),
                    )
                    if not cleanup_confirmed:
                        raise RuntimeError("Profile sandbox cleanup could not be confirmed")
                    profiles[ds_id] = prof.profile
                    records.append(DatasetRecord(
                        dataset=Dataset(
                            id=ds_id, sha256=row["sha256"], sheet=row["sheet"],
                            parser_profile_id=row["parser_profile_id"], header_row=row["header_row"],
                            text_columns=json.loads(row["text_columns_json"]),
                            published_at_column=row["published_at_column"],
                        ),
                        version=row["version"],
                        stored_path=Path(row["stored_path"]),
                        byte_size=row["byte_size"],
                    ))
                ctx = Context(
                    run_id=run_id, datasets=[rec.dataset for rec in records], policy_id="m1",
                    remaining_ms=60_000, plan_retry_count=0, heal_count=0,
                )
                state = "PLAN"
                validated = validate_plan(parsed_plan, ctx=ctx, profiles=profiles)
                state = "DSL_RUN"
                dsl_outcome = run_dsl_plan(
                    runtime.executor, store, runtime.image_id, session_id=session_id,
                    ctx=ctx, validated=validated, profiles=profiles, inputs_root=get_inputs_root(),
                )
                container_triggered = container_triggered or dsl_outcome.container_id is not None
                cleanup_confirmed = _sandbox_clean(
                    runtime, cleanup_confirmed and (dsl_outcome.container_id is None or dsl_outcome.cleanup_confirmed),
                )
                if not cleanup_confirmed:
                    raise RuntimeError("DSL sandbox cleanup could not be confirmed")
                state = "VERIFY"
                bundle = verify_and_publish(
                    dsl_outcome, validated=validated, dataset_records=records,
                    published_root=runtime.published_root, store=store, commit_publication=False,
                )
                state = "SYNTHESIZE"
                answer = synthesize_answer(bundle)
                evidence_refs = [
                    ref.model_dump(mode="json")
                    for block in (answer.blocks if hasattr(answer, "blocks") else [])
                    for ref in block.evidence
                ]
                response = _tool_result({
                    "run_id": run_id,
                    "verification_level": bundle.published.verification_level,
                    "engine_version": DSL_ENGINE_VERSION,
                    "result_id": bundle.published.result_id,
                    "result_sha256": bundle.published.result_sha256,
                    "basis_card": bundle.published.basis_card.model_dump(mode="json"),
                    "metrics": [m.model_dump(mode="json") for m in bundle.manifest.metrics],
                    "table": bundle.table_data,
                    "evidence": evidence_refs,
                    "answer": answer.model_dump(mode="json"),
                })
                assert bundle.pending_artifacts is not None
                store.publish_run_artifacts(
                    run_id, bundle.pending_artifacts, expected_attempt=bundle.publication_attempt,
                    route="dsl", verification_level=bundle.published.verification_level,
                    outcome_kind=answer.outcome.status if hasattr(answer, "outcome") else answer.status,
                    answer_json=answer.model_dump_json(), trace_path=trace.path,
                )
                write_terminal(verification_level=bundle.published.verification_level)
                return response
            except Exception as exc:
                if isinstance(exc, (SandboxRunnerError, SandboxInfraError)):
                    container_triggered = container_triggered or exc.container_triggered
                    cleanup_confirmed = cleanup_confirmed and (
                        not exc.container_triggered or getattr(exc, "cleanup_confirmed", False)
                    )
                cleanup_confirmed = _sandbox_clean(runtime, cleanup_confirmed)
                code, message = _safe_error(exc)
                if not cleanup_confirmed:
                    code, message = "INFRA_ERROR", "Sandbox cleanup could not be confirmed"
                try:
                    if created:
                        _rollback_metric(store, run_id, bundle, clean=cleanup_confirmed, code=code, message=message)
                except Exception:
                    cleanup_confirmed = False
                    raise
                finally:
                    write_terminal(code=code if cleanup_confirmed else "INTERRUPTED")
                    if created and trace is not None:
                        store.update_run_metadata(run_id, trace_path=trace.path)
                if code == "INFRA_ERROR":
                    raise _ToolError(code, message) from exc
                raise
            finally:
                runtime.finish_profile(lease, cleanup_confirmed=_sandbox_clean(runtime, cleanup_confirmed))

        @mcp.tool(
            name="investigate_question",
            description=(
                "Run a natural-language DataPilot analysis or multi-step autonomous investigation on an "
                "authorized session (strictly read-only DSL; Route B Python remains gated by human approval)."
            ),
        )
        async def investigate_question_tool(
            session_id: str,
            question: str,
            dataset_ids: list[str] | None = None,
            rag_enabled: bool = False,
        ) -> CallToolResult:
            return await _run_tool(investigate_question_impl, session_id, question, dataset_ids, rag_enabled)

        def investigate_question_impl(
            session_id: str, question: str, dataset_ids: list[str] | None, rag_enabled: bool,
        ) -> CallToolResult:
            runtime = get_runtime()
            session = _authorized_session(runtime, session_id)
            dataset_records = None
            if dataset_ids is not None:
                dataset_records = []
                for ds_id in dataset_ids:
                    _, row = _authorized_dataset(runtime, session_id, ds_id)
                    dataset_records.append({
                        "dataset_id": row["dataset_id"],
                        "version": row["version"],
                        "sha256": row["sha256"],
                        "sheet": row["sheet"],
                        "parser_profile_id": row["parser_profile_id"],
                        "header_row": row["header_row"],
                        "text_columns": json.loads(row["text_columns_json"]),
                        "published_at_column": row["published_at_column"],
                    })
            handle = runtime.submit_run(
                session_id,
                session["thread_id"],
                question=question,
                dataset_records=dataset_records,
                rag_enabled=rag_enabled,
                authorize_python=False,
            )
            handle.result(timeout=180.0)
            run = runtime.store.get_run_for_session(handle.run_id, session_id)
            detail = run_detail(runtime.store, run, None)
            return _tool_result({
                "run_id": detail["run_id"],
                "status": detail["status"],
                "route": detail["route"],
                "outcome_kind": detail["outcome_kind"],
                "verification_level": detail["verification_level"],
                "rag_sources": detail.get("rag_sources") or [],
                "basis_card": detail.get("basis_card"),
                "answer": detail.get("answer"),
                "investigation": detail.get("investigation"),
                "error_code": detail.get("error_code"),
                "error_hint": detail.get("error_hint"),
            })

        @mcp.tool(
            name="export_run_brief",
            description="Export an audited Markdown or printable HTML executive brief for a completed run.",
        )
        async def export_run_brief_tool(
            session_id: str,
            run_id: str,
            format: BriefFormat = "markdown",
        ) -> CallToolResult:
            return await _run_tool(export_run_brief_impl, session_id, run_id, format)

        def export_run_brief_impl(session_id: str, run_id: str, fmt: BriefFormat) -> CallToolResult:
            runtime = get_runtime()
            _authorized_session(runtime, session_id)
            try:
                run = runtime.store.get_run_for_session(run_id, session_id)
            except PermissionError as exc:
                raise _ToolError("POLICY_DENIED", "Run belongs to another session") from exc
            except LookupError as exc:
                raise _ToolError("NOT_FOUND", "Run was not found") from exc
            filename, media_type, content = render_run_brief(runtime.store, run, fmt=fmt)
            return _tool_result({
                "run_id": run_id,
                "format": fmt,
                "filename": filename,
                "media_type": media_type,
                "content": content,
            })

    return mcp
