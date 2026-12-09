"""Deterministic telemetry aggregation and observability KPIs for DataPilot."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
from math import floor, isfinite
from pathlib import Path
from typing import Any

from agent_app.graph.trace import audit_failure_category, finite_cost
from agent_app.storage.db import RunStore


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _compute_duration_ms(
    created_at_utc: str | None,
    finished_at_utc: str | None,
    *,
    fallback_ms: float | None = None,
) -> float | None:
    start = _parse_iso_datetime(created_at_utc)
    end = _parse_iso_datetime(finished_at_utc)
    if start is not None and end is not None:
        delta_ms = (end - start).total_seconds() * 1000.0
        if isfinite(delta_ms) and delta_ms >= 0.0:
            if delta_ms == 0.0 and fallback_ms is not None and isfinite(fallback_ms) and fallback_ms > 0.0:
                return round(float(fallback_ms), 1)
            return round(delta_ms, 1)
    if fallback_ms is not None and isfinite(fallback_ms) and fallback_ms >= 0.0:
        return round(float(fallback_ms), 1)
    return None


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Compute a linearly interpolated percentile (0..100) rounded to 1 decimal."""
    clean = sorted(float(v) for v in values if isfinite(v) and v >= 0.0)
    if not clean:
        return None
    if len(clean) == 1:
        return round(clean[0], 1)
    clamped = max(0.0, min(100.0, float(pct)))
    pos = (len(clean) - 1) * (clamped / 100.0)
    lo = floor(pos)
    hi = min(len(clean) - 1, lo + 1)
    frac = pos - lo
    value = clean[lo] + (clean[hi] - clean[lo]) * frac
    return round(value, 1)


def _latency_bucket(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if isfinite(v) and v >= 0.0]
    if not clean:
        return {"count": 0, "p50": None, "p95": None, "max": None, "avg": None}
    return {
        "count": len(clean),
        "p50": percentile(clean, 50.0),
        "p95": percentile(clean, 95.0),
        "max": round(max(clean), 1),
        "avg": round(sum(clean) / len(clean), 1),
    }


def _safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 4)


def _read_terminal_trace_metrics(
    trace_path_raw: str | None,
    *,
    logs_root: Path | None,
    run_id: str,
) -> tuple[float | None, float | None]:
    if not trace_path_raw or logs_root is None:
        return None, None
    try:
        path = Path(trace_path_raw).resolve()
        root = Path(logs_root).resolve()
        path.relative_to(root)
    except (OSError, ValueError):
        return None, None
    if not path.is_file():
        return None, None
    duration_ms: float | None = None
    model_ms: float | None = None
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and rec.get("run_id") == run_id and rec.get("event") == "terminal":
                    raw_dur = rec.get("duration_ms")
                    raw_mod = rec.get("model_ms")
                    if isinstance(raw_dur, (int, float)) and isfinite(raw_dur):
                        duration_ms = float(raw_dur)
                    if isinstance(raw_mod, (int, float)) and isfinite(raw_mod):
                        model_ms = float(raw_mod)
    except OSError:
        return None, None
    return duration_ms, model_ms


def _run_route_label(run: Mapping[str, Any]) -> str:
    outcome_kind = run.get("outcome_kind")
    if outcome_kind == "investigation":
        return "investigation"
    route = run.get("route")
    if route in {"dsl", "python", "decision"}:
        return str(route)
    return "unknown"


def summarize_run_telemetry(
    store: RunStore,
    run_id: str,
    *,
    run: Mapping[str, Any] | None = None,
    trace_records: Sequence[Mapping[str, Any]] | None = None,
    logs_root: Path | None = None,
) -> dict[str, Any]:
    """Return per-run structured telemetry summary for trace inspection and evals."""
    run_row = dict(run) if run is not None else (dict(r) if (r := store.get_run(run_id)) is not None else {})
    usage = store.get_run_model_usage(run_id)
    rows = usage["rows"]

    trace_duration_ms: float | None = None
    trace_model_ms: float | None = None
    if trace_records:
        for rec in reversed(trace_records):
            if rec.get("event") == "terminal":
                raw_dur = rec.get("duration_ms")
                raw_mod = rec.get("model_ms")
                if isinstance(raw_dur, (int, float)) and isfinite(raw_dur):
                    trace_duration_ms = float(raw_dur)
                if isinstance(raw_mod, (int, float)) and isfinite(raw_mod):
                    trace_model_ms = float(raw_mod)
                break
    elif run_row.get("trace_path") and logs_root is not None:
        trace_duration_ms, trace_model_ms = _read_terminal_trace_metrics(
            run_row.get("trace_path"), logs_root=logs_root, run_id=run_id,
        )

    duration_ms = _compute_duration_ms(
        run_row.get("created_at_utc"),
        run_row.get("finished_at_utc"),
        fallback_ms=trace_duration_ms,
    )

    stage_buckets: dict[str, dict[str, Any]] = {}
    for row in rows:
        stage = str(row["stage"])
        bucket = stage_buckets.setdefault(
            stage,
            {
                "stage": stage,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "cost_usd": Decimal(0),
            },
        )
        bucket["calls"] += 1
        bucket["input_tokens"] += int(row["input_tokens"] or 0)
        bucket["output_tokens"] += int(row["output_tokens"] or 0)
        bucket["cached_input_tokens"] += int(row["cached_input_tokens"] or 0)
        bucket["cost_usd"] += Decimal(row["cost_usd"])

    stages = [
        {
            "stage": bucket["stage"],
            "calls": bucket["calls"],
            "input_tokens": bucket["input_tokens"],
            "output_tokens": bucket["output_tokens"],
            "cached_input_tokens": bucket["cached_input_tokens"],
            "cache_hit_rate": _safe_ratio(bucket["cached_input_tokens"], bucket["input_tokens"]),
            "cost_usd": round(finite_cost(bucket["cost_usd"]) or 0.0, 6),
        }
        for bucket in stage_buckets.values()
    ]

    input_tokens = int(usage["input_tokens"])
    cached_tokens = int(usage["cached_input_tokens"])
    cost_usd = round(finite_cost(usage["cost_usd"]) or 0.0, 6)
    error_code = run_row.get("error_code")

    return {
        "run_id": run_id,
        "status": run_row.get("status"),
        "route": _run_route_label(run_row) if run_row else None,
        "outcome_kind": run_row.get("outcome_kind"),
        "verification_level": run_row.get("verification_level"),
        "duration_ms": duration_ms,
        "model_ms": round(trace_model_ms, 1) if trace_model_ms is not None else None,
        "model_call_count": int(usage["call_count"]),
        "billed_calls": int(usage["billed_calls"]),
        "input_tokens": input_tokens,
        "output_tokens": int(usage["output_tokens"]),
        "cached_input_tokens": cached_tokens,
        "cache_hit_rate": _safe_ratio(cached_tokens, input_tokens),
        "cost_usd": cost_usd,
        "transport_retries": int(usage["transport_retries"]),
        "self_heal_calls": sum(usage["heal_round_calls"].values()),
        "usage_sources": list(usage["usage_sources"]),
        "stages": stages,
        "error_code": error_code,
        "audit_failure_category": audit_failure_category(error_code),
    }


def build_observability_summary(
    store: RunStore,
    *,
    session_id: str | None = None,
    days: int = 7,
    recent_limit: int = 20,
    logs_root: Path | None = None,
) -> dict[str, Any]:
    """Aggregate operational telemetry KPIs across runs and model_usage."""
    now = datetime.now(UTC)
    clamped_days = max(0, min(int(days), 365))
    since_utc = (now - timedelta(days=clamped_days)).isoformat() if clamped_days > 0 else None

    run_rows = store.list_runs_for_observability(session_id=session_id, since_utc=since_utc, limit=1000)
    runs = [
        d
        for row in run_rows
        if (d := dict(row))
        and not str(d["run_id"]).startswith("inv_")
        and (d.get("question") or d.get("route") or d.get("outcome_kind"))
    ]
    run_ids = [str(run["run_id"]) for run in runs]
    usage_rows = store.list_model_usage_for_runs(run_ids)

    usage_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in usage_rows:
        usage_by_run[str(row["run_id"])].append(dict(row))

    status_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    verification_counts: Counter[str] = Counter()
    failure_codes: Counter[str] = Counter()
    failure_categories: Counter[str] = Counter()

    overall_latencies: list[float] = []
    single_turn_latencies: list[float] = []
    investigation_latencies: list[float] = []

    recent_runs: list[dict[str, Any]] = []
    safe_recent_limit = max(1, min(int(recent_limit), 50))

    for idx, run in enumerate(runs):
        rid = str(run["run_id"])
        status = str(run.get("status") or "UNKNOWN")
        status_counts[status] += 1

        route_label = _run_route_label(run)
        route_counts[route_label] += 1

        ver = run.get("verification_level")
        if ver:
            verification_counts[str(ver)] += 1
        elif route_label == "investigation" and status == "SUCCEEDED":
            verification_counts["investigation"] += 1

        err_code = run.get("error_code")
        if status in {"FAILED", "INTERRUPTED", "CANCELLED"} and err_code:
            failure_codes[str(err_code)] += 1
            cat = audit_failure_category(str(err_code)) or "other"
            failure_categories[cat] += 1

        fallback_dur: float | None = None
        if run.get("finished_at_utc") is None and status != "RUNNING" and run.get("trace_path") and logs_root is not None:
            fallback_dur, _ = _read_terminal_trace_metrics(run.get("trace_path"), logs_root=logs_root, run_id=rid)
        duration_ms = _compute_duration_ms(
            run.get("created_at_utc"),
            run.get("finished_at_utc"),
            fallback_ms=fallback_dur,
        )
        if duration_ms is not None and status != "RUNNING":
            overall_latencies.append(duration_ms)
            if route_label == "investigation":
                investigation_latencies.append(duration_ms)
            else:
                single_turn_latencies.append(duration_ms)

        if idx < safe_recent_limit:
            r_usage = usage_by_run.get(rid, [])
            r_in = sum(int(u.get("input_tokens") or 0) for u in r_usage)
            r_out = sum(int(u.get("output_tokens") or 0) for u in r_usage)
            r_cached = sum(int(u.get("cached_input_tokens") or 0) for u in r_usage)
            r_cost = sum((Decimal(str(u["cost_usd"])) for u in r_usage), Decimal(0))
            q_raw = str(run.get("question") or "").strip()
            q_short = (q_raw[:117] + "...") if len(q_raw) > 120 else q_raw
            recent_runs.append(
                {
                    "run_id": rid,
                    "session_id": run.get("session_id"),
                    "question": q_short,
                    "status": status,
                    "route": route_label,
                    "outcome_kind": run.get("outcome_kind"),
                    "verification_level": run.get("verification_level"),
                    "duration_ms": duration_ms,
                    "model_calls": len(r_usage),
                    "input_tokens": r_in,
                    "output_tokens": r_out,
                    "cached_input_tokens": r_cached,
                    "cache_hit_rate": _safe_ratio(r_cached, r_in),
                    "cost_usd": round(finite_cost(r_cost) or 0.0, 6),
                    "error_code": err_code,
                    "created_at_utc": run.get("created_at_utc"),
                }
            )

    total_calls = len(usage_rows)
    billed_calls = sum(int(u["billed"] or 0) for u in usage_rows)
    total_in = sum(int(u["input_tokens"] or 0) for u in usage_rows)
    total_out = sum(int(u["output_tokens"] or 0) for u in usage_rows)
    total_cached = sum(int(u["cached_input_tokens"] or 0) for u in usage_rows)
    total_cost = sum((Decimal(str(u["cost_usd"])) for u in usage_rows), Decimal(0))
    transport_retries = sum(int(u["transport_retry"] or 0) for u in usage_rows)
    self_heal_calls = sum(1 for u in usage_rows if u["stage"] == "SELF_HEAL")

    stage_agg: dict[str, dict[str, Any]] = {}
    model_agg: dict[tuple[str, str], dict[str, Any]] = {}
    for row in usage_rows:
        st = str(row["stage"])
        sb = stage_agg.setdefault(
            st,
            {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "cost_usd": Decimal(0)},
        )
        sb["calls"] += 1
        sb["input_tokens"] += int(row["input_tokens"] or 0)
        sb["output_tokens"] += int(row["output_tokens"] or 0)
        sb["cached_input_tokens"] += int(row["cached_input_tokens"] or 0)
        sb["cost_usd"] += Decimal(str(row["cost_usd"]))

        mk = (str(row["provider"]), str(row["model_alias"]))
        mb = model_agg.setdefault(
            mk,
            {
                "provider": mk[0],
                "model_alias": mk[1],
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "cost_usd": Decimal(0),
            },
        )
        mb["calls"] += 1
        mb["input_tokens"] += int(row["input_tokens"] or 0)
        mb["output_tokens"] += int(row["output_tokens"] or 0)
        mb["cached_input_tokens"] += int(row["cached_input_tokens"] or 0)
        mb["cost_usd"] += Decimal(str(row["cost_usd"]))

    total_runs = len(runs)
    succeeded = status_counts.get("SUCCEEDED", 0)
    running = status_counts.get("RUNNING", 0)
    completed = max(0, total_runs - running)
    total_cost_float = round(finite_cost(total_cost) or 0.0, 6)

    return {
        "scope": {
            "mode": "session" if session_id is not None else "workspace",
            "session_id": session_id,
            "days": clamped_days,
            "generated_at_utc": now.isoformat(),
        },
        "runs": {
            "total": total_runs,
            "succeeded": succeeded,
            "failed": status_counts.get("FAILED", 0),
            "running": running,
            "cancelled": status_counts.get("CANCELLED", 0),
            "interrupted": status_counts.get("INTERRUPTED", 0),
            "success_rate": _safe_ratio(succeeded, completed),
            "by_route": dict(route_counts),
            "by_verification_level": dict(verification_counts),
            "failures_by_code": dict(failure_codes),
            "failures_by_category": dict(failure_categories),
        },
        "tokens_and_cost": {
            "total_model_calls": total_calls,
            "billed_calls": billed_calls,
            "avg_calls_per_run": round(total_calls / total_runs, 2) if total_runs > 0 else 0.0,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_cached_input_tokens": total_cached,
            "prompt_cache_hit_rate": _safe_ratio(total_cached, total_in),
            "total_cost_usd": total_cost_float,
            "avg_cost_per_run_usd": round(total_cost_float / total_runs, 6) if total_runs > 0 else 0.0,
            "transport_retries": transport_retries,
            "self_heal_calls": self_heal_calls,
            "by_stage": {
                stage: {
                    "calls": data["calls"],
                    "input_tokens": data["input_tokens"],
                    "output_tokens": data["output_tokens"],
                    "cached_input_tokens": data["cached_input_tokens"],
                    "cache_hit_rate": _safe_ratio(data["cached_input_tokens"], data["input_tokens"]),
                    "cost_usd": round(finite_cost(data["cost_usd"]) or 0.0, 6),
                }
                for stage, data in sorted(stage_agg.items())
            },
            "by_model": [
                {
                    "provider": data["provider"],
                    "model_alias": data["model_alias"],
                    "calls": data["calls"],
                    "input_tokens": data["input_tokens"],
                    "output_tokens": data["output_tokens"],
                    "cached_input_tokens": data["cached_input_tokens"],
                    "cache_hit_rate": _safe_ratio(data["cached_input_tokens"], data["input_tokens"]),
                    "cost_usd": round(finite_cost(data["cost_usd"]) or 0.0, 6),
                }
                for data in sorted(model_agg.values(), key=lambda x: (-x["calls"], x["model_alias"]))
            ],
        },
        "latency_ms": {
            "overall": _latency_bucket(overall_latencies),
            "single_turn": _latency_bucket(single_turn_latencies),
            "investigation": _latency_bucket(investigation_latencies),
        },
        "recent_runs": recent_runs,
    }
