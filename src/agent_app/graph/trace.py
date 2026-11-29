"""Write local state events without logging inputs or artifact contents."""

import json
import re
from pathlib import Path
from typing import Literal

from agent_app.schemas import BoundaryReasonCode, FailureCode, VerificationLevel

StateName = Literal["PROFILE", "PLAN", "DSL_RUN", "CODEGEN", "SANDBOX_RUN", "SELF_HEAL", "VERIFY", "SYNTHESIZE"]
EventName = Literal["enter", "exit", "retry", "terminal"]
EventStatus = Literal["running", "completed", "failed", "retrying"]
RouteName = Literal["dsl", "python", "decision"]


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
        state: StateName,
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
    ) -> None:
        record = {
            "trace_id": self.trace_id, "run_id": self.run_id, "event_seq": self.event_seq + 1,
            "state": state, "event": event, "status": status, "attempt": attempt,
            "plan_retry_count": plan_retry_count, "heal_count": heal_count, "reason_code": reason_code,
            "route": route, "verification_level": verification_level, "started_at_utc": started_at_utc,
            "duration_ms": duration_ms, "container_triggered": container_triggered,
            "image_digest": image_digest,
        }
        if route == "python" or error_fingerprint is not None:
            record["error_fingerprint"] = error_fingerprint
        line = json.dumps(record, allow_nan=False, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")
        self.event_seq += 1
