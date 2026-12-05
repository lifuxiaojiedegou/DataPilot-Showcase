"""Analyze saved planning attempts with one classifier for both feedback arms.

Run from the project environment: python scripts/analyze_live_eval.py <run-dir> [...]
Each output row covers one archive. No model, database or Docker access is needed.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from agent_app.dsl.validator import PlanValidationError
from agent_app.llm.client import LlmOutputTruncatedError, LlmResponse, LlmResponseFormatError, LlmUsage
from agent_app.llm.planner import parse_plan_proposal


def schema_diagnosis(attempt):
    """Return a structured cause, an accepted schema, or missing evidence."""
    text = attempt["proposal_text"]
    if text is None:
        return ("unobserved", "")
    response = LlmResponse(text, "", attempt["finish_reason"], LlmUsage())
    try:
        parse_plan_proposal(response.json_object())
    except LlmOutputTruncatedError:
        return ("output_truncated", "$")
    except LlmResponseFormatError:
        return ("invalid_json", "$")
    except PlanValidationError as error:
        if error.feedback is not None:
            return (error.feedback.reason, error.feedback.location)
        return ("unclassified", "")
    # A graph-level rejection may follow successful Pydantic validation.
    if attempt["error_code"] == "SCHEMA_INVALID":
        return ("unclassified", "")
    return ("valid_schema", "")


def _read_verified(path, expected_hash):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"Archive checksum mismatch: {path}")
    return json.loads(raw)


def _count_cache(cache, calls):
    for call in calls:
        usage = call["usage"] or {}
        bucket = cache["retry" if call["retry_index"] else "initial"]
        bucket["calls"] += 1
        hit, miss = usage.get("prompt_cache_hit_tokens"), usage.get("prompt_cache_miss_tokens")
        if hit is not None and miss is not None:
            bucket.update(reported_calls=1, hit_tokens=hit, miss_tokens=miss)


def analyze_round(archive):
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError(f"Cannot analyze an incomplete round: {archive}")
    report = _read_verified(archive / "report.json", manifest["report_sha256"])
    failures = Counter()
    levels = {}
    cache = {key: Counter(calls=0, reported_calls=0, hit_tokens=0, miss_tokens=0) for key in ("initial", "retry")}
    field_errors = Counter(tasks=0, with_next_observed=0, next_schema_valid=0, ultimately_passed=0)
    comparable = repeated = 0
    pass_by_task = {}
    for run in report["runs"]:
        task = run["task_id"]
        passed = run["first_pass_attempt"] == 1
        pass_by_task[task] = passed
        level = levels.setdefault(run["level"], {"passed": 0, "total": 0})
        level["passed"] += int(passed)
        level["total"] += 1
        path = archive / "tasks" / task / "attempts.json"
        calls = _read_verified(path, manifest["tasks"][task]["attempts_sha256"])
        if manifest["mode"] == "live":
            _count_cache(cache, calls)
        # Transport retries may repeat a dispatch at the same planning index.
        # Only the final dispatch at that index is the outcome of that proposal.
        by_index = {call["retry_index"]: call for call in calls}
        attempts = [by_index[index] for index in sorted(by_index)]
        diagnoses = [schema_diagnosis(attempt) for attempt in attempts]
        first_field = None
        for i, (attempt, diagnosis) in enumerate(zip(attempts, diagnoses)):
            if attempt["error_code"] != "SCHEMA_INVALID":
                continue
            reason, location = diagnosis
            failures[reason] += 1
            if first_field is None and location and location != "$":
                first_field = i
            if location and i + 1 < len(attempts):
                following = diagnoses[i + 1]
                if following[0] not in {"unobserved", "unclassified"}:
                    comparable += 1
                    repeated += int(following == diagnosis)
        if first_field is not None:
            field_errors["tasks"] += 1
            field_errors["ultimately_passed"] += int(passed)
            if first_field + 1 < len(attempts):
                following = diagnoses[first_field + 1][0]
                field_errors["with_next_observed"] += int(following not in {"unobserved", "unclassified"})
                field_errors["next_schema_valid"] += int(following == "valid_schema")
    for bucket in cache.values():
        tokens = bucket["hit_tokens"] + bucket["miss_tokens"]
        bucket["hit_fraction"] = bucket["hit_tokens"] / tokens if tokens else None
    return {
        "archive": str(archive),
        "mode": manifest["mode"],
        "feedback_mode": manifest["feedback_mode"],
        "round": manifest["round"],
        "pass_at_1": report["summary"]["pass_at_1"],
        "levels": levels,
        "passed_by_task": pass_by_task,
        "schema_rejections": failures,
        "same_schema_error_on_next_proposal": {"repeated": repeated, "comparable_pairs": comparable},
        "tasks_with_field_error": field_errors,
        "cache": cache,
        "latency_and_cost": report["summary"]["latency_and_cost"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([analyze_round(path) for path in args.archives], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
