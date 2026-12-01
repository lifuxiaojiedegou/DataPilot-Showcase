"""Standard MCP Server (mcp==1.26.0) mounted on FastAPI Streamable HTTP (RFC §1 & §7)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

from agent_app.dsl.validator import validate_plan
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.runtime_core.metrics import (
    DSL_ENGINE_VERSION,
    METRIC_REGISTRY,
    list_financial_metrics as registry_list_financial_metrics,
)
from agent_app.sandbox.dsl_runner import run_dsl_plan
from agent_app.sandbox.executor import SandboxInfraError, SandboxRunnerError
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
    ResultField,
    RiskFree,
    SortKey,
    Step,
)
from agent_app.storage.intake import DatasetRecord
from agent_app.synthesize.templates import synthesize_answer
from agent_app.verify.verifier import verify_and_publish


def _resolve_column_id(profile, name: str) -> str:
    by_id = {col.id: col.id for col in profile.columns}
    if name in by_id:
        return name
    folded = name.strip().casefold()
    matches = [col.id for col in profile.columns if col.label.strip().casefold() == folded]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Column '{name}' is not present or ambiguous in dataset '{profile.dataset_id}'")


def _build_metric_plan(
    *,
    dataset_id: str,
    profile,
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

    resolved_fields = [_resolve_column_id(profile, f) for f in fields]
    resolved_date = _resolve_column_id(profile, date_column) if date_column else None
    resolved_group = [_resolve_column_id(profile, g) for g in (group_by or ())]
    resolved_rf = None
    if risk_free is not None:
        rf_copy = dict(risk_free)
        if rf_copy.get("column"):
            rf_copy["column"] = _resolve_column_id(profile, str(rf_copy["column"]))
        resolved_rf = RiskFree.model_validate(rf_copy)

    steps: list[Step] = []
    source_step = dataset_id

    if filters:
        parsed_filters = []
        for raw_filter in filters:
            item = dict(raw_filter)
            item["column_id"] = _resolve_column_id(profile, str(item["column_id"]))
            parsed_filters.append(Filter.model_validate(item))
        steps.append(
            Step(
                id="s_filter",
                op="filter",
                inputs=[source_step],
                columns=[],
                options=Options(filters=parsed_filters),
            )
        )
        source_step = "s_filter"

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
    if resolved_date is not None:
        metric_opts["date_column"] = resolved_date
    if spec.requires_calendar:
        if resolved_date is None:
            raise ValueError(f"Metric '{metric_name}' requires date_column")
        metric_opts["calendar"] = Calendar(source_step=dataset_id, date_column=resolved_date)
    if resolved_group:
        metric_opts["group_by"] = resolved_group

    steps.append(
        Step(
            id="s_metric",
            op="metric",
            inputs=[source_step],
            columns=[],
            options=Options(**metric_opts),
        )
    )

    result_fields: list[ResultField] = []
    for g_col in resolved_group:
        result_fields.append(ResultField(field=g_col, source_field=g_col, type="string", unit=None, nullable=True))
    result_fields.append(
        ResultField(field=metric_name, source_field=metric_name, type="decimal", unit=None, nullable=True)
    )
    for idx, aux in enumerate(aux_names):
        kind = spec.aux_kinds[idx] if idx < len(spec.aux_kinds) else "string"
        mapped_type = "integer" if kind == "integer" else "decimal" if kind == "decimal" else "string"
        result_fields.append(
            ResultField(field=aux, source_field=aux, type=mapped_type, unit=None, nullable=True)
        )

    is_table = bool(resolved_group) or spec.mode == "row"
    if is_table:
        key_cols = list(resolved_group)
        if not key_cols and resolved_date is not None:
            result_fields.insert(
                0, ResultField(field=resolved_date, source_field=resolved_date, type="string", unit=None, nullable=False)
            )
            key_cols = [resolved_date]
        elif not key_cols:
            first_col = profile.columns[0].id
            if all(rf.source_field != first_col for rf in result_fields):
                result_fields.insert(
                    0, ResultField(field=first_col, source_field=first_col, type="string", unit=None, nullable=True)
                )
            key_cols = [first_col]
        order_by = [SortKey(column_id=col, direction="asc") for col in key_cols[:4]]
        output_spec = OutputSpec(
            kind="table",
            source="s_metric",
            fields=result_fields,
            key_columns=key_cols[:4],
            order_by=order_by,
            chart=None,
        )
    else:
        output_spec = OutputSpec(
            kind="scalar",
            source="s_metric",
            fields=result_fields,
            key_columns=[],
            order_by=[],
            chart=None,
        )

    return PlanOut(route="dsl", steps=steps, result=output_spec, boundary=None)


def build_mcp_server(
    *,
    get_runtime: Callable[[], InteractiveRuntime],
    get_inputs_root: Callable[[], Path],
) -> FastMCP:
    """Create the loopback FastMCP server exposing the 3 RFC §7 thin-wrapper tools."""
    mcp = FastMCP(
        "agent-research",
        host="127.0.0.1",
        port=8000,
        streamable_http_path="/mcp",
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
    def profile_dataset_tool(session_id: str, dataset_id: str) -> dict[str, Any]:
        runtime = get_runtime()
        if not runtime.ready:
            raise RuntimeError("Interactive runtime is not ready")
        store = runtime.store
        try:
            row = store.get_dataset_for_session(session_id, dataset_id)
        except LookupError as exc:
            raise PermissionError(f"Dataset '{dataset_id}' is not authorized for session '{session_id}'") from exc

        lease = runtime.execution_slot.try_acquire(f"mcp_profile_{uuid4().hex}", "mcp_profile")
        cleanup_confirmed = True
        try:
            result = run_profile_dataset(
                runtime.executor,
                store,
                runtime.image_id,
                session_id=session_id,
                dataset_id=dataset_id,
                dataset_version=row["version"],
                inputs_root=get_inputs_root(),
            )
            cleanup_confirmed = not result.container_triggered or result.cleanup_confirmed
            if not cleanup_confirmed:
                raise RuntimeError("Sandbox cleanup could not be confirmed")
            return {
                "session_id": session_id,
                "dataset_id": dataset_id,
                "version": row["version"],
                "sha256": row["sha256"],
                "profile": result.profile.model_dump(mode="json"),
            }
        except (SandboxRunnerError, SandboxInfraError) as exc:
            cleanup_confirmed = not exc.container_triggered or getattr(exc, "cleanup_confirmed", False)
            raise
        finally:
            runtime.finish_profile(lease, cleanup_confirmed=cleanup_confirmed)

    @mcp.tool(
        name="run_dsl_metric",
        description="Execute an audited financial DSL metric on an authorized dataset and return verified evidence.",
    )
    def run_dsl_metric_tool(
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
    ) -> dict[str, Any]:
        if metric_name not in METRIC_REGISTRY:
            raise PermissionError(f"Metric '{metric_name}' is not registered in the audited metric registry")
        runtime = get_runtime()
        if not runtime.ready:
            raise RuntimeError("Interactive runtime is not ready")
        store = runtime.store
        try:
            row = store.get_dataset_for_session(session_id, dataset_id)
        except LookupError as exc:
            raise PermissionError(f"Dataset '{dataset_id}' is not authorized for session '{session_id}'") from exc

        run_id = f"run_{uuid4().hex}"
        lease = runtime.execution_slot.try_acquire(run_id, "mcp_metric")
        cleanup_confirmed = True
        try:
            profile_res = run_profile_dataset(
                runtime.executor,
                store,
                runtime.image_id,
                session_id=session_id,
                dataset_id=dataset_id,
                dataset_version=row["version"],
                inputs_root=get_inputs_root(),
            )
            cleanup_confirmed = not profile_res.container_triggered or profile_res.cleanup_confirmed
            if not cleanup_confirmed:
                raise RuntimeError("Profile sandbox cleanup could not be confirmed")

            profile = profile_res.profile
            record = DatasetRecord(
                dataset=Dataset(
                    id=row["dataset_id"],
                    sha256=row["sha256"],
                    sheet=row["sheet"],
                    parser_profile_id=row["parser_profile_id"],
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
            plan = _build_metric_plan(
                dataset_id=dataset_id,
                profile=profile,
                metric_name=metric_name,
                fields=fields,
                date_column=date_column,
                group_by=group_by,
                filters=filters,
                frequency=frequency,
                periods_per_year=periods_per_year,
                risk_free=risk_free,
                auxiliary_outputs=auxiliary_outputs,
            )
            validated = validate_plan(plan, ctx=ctx, profiles={dataset_id: profile})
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
            cleanup_confirmed = cleanup_confirmed and (
                dsl_outcome.container_id is None or dsl_outcome.cleanup_confirmed
            )
            if not cleanup_confirmed:
                raise RuntimeError("DSL sandbox cleanup could not be confirmed")

            bundle = verify_and_publish(
                dsl_outcome,
                validated=validated,
                dataset_records=[record],
                published_root=runtime.published_root,
                store=store,
                commit_publication=True,
            )
            answer = synthesize_answer(bundle)
            evidence_refs = [
                ref.model_dump(mode="json")
                for block in (answer.blocks if hasattr(answer, "blocks") else [])
                for ref in block.evidence
            ]
            return {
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
            }
        except (SandboxRunnerError, SandboxInfraError) as exc:
            cleanup_confirmed = not exc.container_triggered or getattr(exc, "cleanup_confirmed", False)
            raise
        finally:
            runtime.finish_profile(lease, cleanup_confirmed=cleanup_confirmed)

    return mcp
