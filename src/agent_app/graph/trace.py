"""Write local state events without logging inputs or artifact contents."""

import json
import re
from decimal import Decimal
from math import isfinite
from pathlib import Path
from typing import Literal

from agent_app.schemas import BoundaryReasonCode, FailureCode, VerificationLevel

StateName = Literal["PROFILE", "PLAN", "DSL_RUN", "CODEGEN", "SANDBOX_RUN", "SELF_HEAL", "VERIFY", "SYNTHESIZE"]
EventName = Literal["enter", "exit", "retry", "terminal"]
EventStatus = Literal["running", "completed", "failed", "retrying"]
RouteName = Literal["dsl", "python", "decision"]

_FAILURE_CATEGORIES = {
    "INPUT_INVALID": "schema",
    "DATA_AMBIGUOUS": "schema",
    "SCHEMA_INVALID": "schema",
    "SYNTAX_ERROR": "syntax",
    "COLUMN_MISMATCH": "column_or_dtype",
    "TYPE_ERROR": "column_or_dtype",
    "MISSING_OUTPUT": "missing_output",
    "INVARIANT_VIOLATION": "invariant_violation",
    "POLICY_DENIED": "policy",
    "TIMEOUT": "timeout",
    "RESOURCE_LIMIT": "resource",
    "PROVIDER_ERROR": "provider",
    "BUDGET_EXHAUSTED": "budget",
    "INFRA_ERROR": "infra",
    "CANCELLED": "cancelled",
    "INTERRUPTED": "infra",
}


def audit_failure_category(code: FailureCode | str | None) -> str | None:
    return _FAILURE_CATEGORIES.get(code)


def finite_cost(cost: Decimal | float | None) -> float | None:
    if cost is None:
        return None
    try:
        value = float(cost)
    except (ValueError, OverflowError):
        return None
    return value if isfinite(value) else None


class TraceWriter:
    def __init__(self, logs_root: Path, *, trace_id: str, run_id: str) -> None:
        self.trace_id = trace_id
        self.run_id = run_id
        self.event_seq = 0
        for identifier in (trace_id, run_id):
            if re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", identifier) is None:
                raise ValueError("A valid trace and run ID are required")
        self.path = Path(logs_root) / f"{trace_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf-8"):
            pass

    def write(
        self,
        *,
        state: StateName | Literal["FOLLOWUP"],
        event: EventName,
        status: EventStatus,
        plan_retry_count: int,
        reason_code: FailureCode | BoundaryReasonCode | None,
        route: RouteName | None,
        verification_level: VerificationLevel | None,
        started_at_utc: str,
        duration_ms: float | None,
        container_triggered: bool,
        image_digest: str | None,
        attempt: int = 1,
        heal_count: int = 0,
        error_fingerprint: str | None = None,
        model_ms: float | None = None,
        container_start_ms: float | None = None,
        python_import_ms: float | None = None,
        exec_ms: float | None = None,
        collect_ms: float | None = None,
        verify_ms: float | None = None,
        cleanup_ms: float | None = None,
        provider: str | None = None,
        model_alias: str | None = None,
        prompt_version: str | None = None,
        schema_version: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        usage_source: str | None = None,
        model_call_count: int | None = None,
        cost_usd: Decimal | float | None = None,
        pricing_version: str | None = None,
        container_id: str | None = None,
        policy_version: str | None = None,
        container_exit_code: int | None = None,
        oom: bool | None = None,
        timeout: bool | None = None,
        cleanup_confirmed: bool | None = None,
        log_truncated: bool | None = None,
        artifacts: list[dict[str, object]] | None = None,
        audit_failure_category: str | None = None,
        rag_sources: list[str] | None = None,
        cached_input_tokens: int | None = None,
    ) -> None:
        record = {
            "trace_id": self.trace_id, "run_id": self.run_id, "event_seq": self.event_seq + 1,
            "state": state, "event": event, "status": status, "attempt": attempt,
            "plan_retry_count": plan_retry_count, "heal_count": heal_count, "reason_code": reason_code,
            "route": route, "verification_level": verification_level, "started_at_utc": started_at_utc,
            "duration_ms": duration_ms, "container_triggered": container_triggered,
            "image_digest": image_digest, "error_fingerprint": error_fingerprint,
            "model_ms": model_ms, "container_start_ms": container_start_ms,
            "python_import_ms": python_import_ms, "exec_ms": exec_ms,
            "collect_ms": collect_ms, "verify_ms": verify_ms, "cleanup_ms": cleanup_ms,
            "provider": provider, "model_alias": model_alias, "prompt_version": prompt_version,
            "schema_version": schema_version, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "usage_source": usage_source, "model_call_count": model_call_count,
            "cost_usd": finite_cost(cost_usd), "pricing_version": pricing_version,
            "container_id": container_id, "policy_version": policy_version,
            "container_exit_code": container_exit_code, "oom": oom, "timeout": timeout,
            "cleanup_confirmed": cleanup_confirmed, "log_truncated": log_truncated,
            "artifacts": artifacts, "audit_failure_category": audit_failure_category,
        }
        if rag_sources is not None:
            record["rag_sources"] = rag_sources
        if cached_input_tokens is not None:
            record["cached_input_tokens"] = cached_input_tokens
        line = json.dumps(record, allow_nan=False, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")
        self.event_seq += 1
