"""Score normalized offline submissions. Run --self-test to verify the benchmark."""

import argparse
import copy
import hashlib
import json
import math
import re
import struct
import tempfile
import zlib
from collections import Counter
from decimal import Decimal
from pathlib import Path


HERE = Path(__file__).resolve().parent
MAX_HEALS = 2
REQUIRED_ROUNDS = 3
LEVELS = {"L1": 6, "L2": 6, "L3": 6, "L4": 6}
DECISIONS = {
    "refused": {"missing_field", "unsupported_forecast"},
    "empty": {"no_matching_rows"},
    "undefined": {"zero_denominator"},
    "clarification": {"ambiguous_metric"},
    "unavailable": {"no_published_report"},
}
VERIFICATION_LEVELS = {"verified_dsl", "sandbox_audited"}
DECIMAL_PATTERN = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys, parse_constant=reject_constant,
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_digest(value):
    return digest(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8"))


def pointer(path, key):
    escaped = str(key).replace("~", "~0").replace("/", "~1")
    return f"{path}/{escaped}"


def matches_type(value, kind):
    if kind == "number":
        return type(value) is int or (type(value) is float and math.isfinite(value))
    return type(value) is {
        "object": dict, "array": list, "string": str, "integer": int, "null": type(None), "boolean": bool,
    }[kind]


def check_schema(value, schema, definitions, path=""):
    """Validate the JSON Schema subset used by output_schemas.json."""
    if "$ref" in schema:
        return check_schema(value, definitions[schema["$ref"].removeprefix("#/$defs/")], definitions, path)
    kinds = schema.get("type")
    if isinstance(kinds, str):
        kinds = [kinds]
    if kinds and not any(matches_type(value, kind) for kind in kinds):
        return [f"schema:type:{path or '/'}"]
    if "const" in schema and value != schema["const"]:
        return [f"schema:const:{path}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"schema:enum:{path}"]
    if "pattern" in schema and isinstance(value, str) and not re.fullmatch(schema["pattern"], value):
        return [f"schema:pattern:{path}"]
    if "minimum" in schema and value < schema["minimum"]:
        return [f"schema:minimum:{path}"]
    if "oneOf" in schema and sum(not check_schema(value, rule, definitions, path) for rule in schema["oneOf"]) != 1:
        return [f"schema:oneOf:{path or '/'}"]
    errors = [error for rule in schema.get("allOf", [])
              for error in check_schema(value, rule, definitions, path)]
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties")
        errors.extend(f"schema:missing:{pointer(path, key)}" for key in schema.get("required", []) if key not in value)
        for key, item in value.items():
            if key in properties:
                errors.extend(check_schema(item, properties[key], definitions, pointer(path, key)))
            elif additional is False:
                errors.append(f"schema:extra:{pointer(path, key)}")
            elif isinstance(additional, dict):
                errors.extend(check_schema(item, additional, definitions, pointer(path, key)))
        return errors
    if isinstance(value, list) and "items" in schema:
        errors.extend(error for i, item in enumerate(value)
                      for error in check_schema(item, schema["items"], definitions, pointer(path, i)))
    return errors


def is_number(value):
    return matches_type(value, "number") or (
        isinstance(value, str) and DECIMAL_PATTERN.fullmatch(value) is not None
    )


def numeric_leaves(value, path=""):
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in numeric_leaves(item, pointer(path, key)).items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in numeric_leaves(item, pointer(path, i)).items()}
    return {path: value} if is_number(value) else {}


def numeric_result(result):
    return {
        path: value for key, item in result.items() if key not in {"artifact", "units"}
        for path, value in numeric_leaves(item, pointer("", key)).items()
    }


def equal_value(actual, expected, rule):
    if expected is None:
        return actual is None
    if "abs_tol" in rule or "rel_tol" in rule:
        if not matches_type(actual, "number"):
            return False
        actual, expected = Decimal(str(actual)), Decimal(str(expected))
        tolerance = max(Decimal(str(rule.get("abs_tol", 0))), Decimal(str(rule.get("rel_tol", 0))) * abs(expected))
        return abs(actual - expected) <= tolerance
    if rule.get("type") == "decimal" or (isinstance(expected, str) and is_number(expected)):
        return isinstance(actual, str) and is_number(actual) and Decimal(actual) == Decimal(expected)
    return type(actual) is type(expected) and actual == expected


def value_rules(result, answer, errors):
    """Pair each submitted result value with its expected value and comparison rule."""
    if answer["kind"] in {"scalar", "decision"}:
        fields = result.get("fields")
        if not isinstance(fields, dict):
            return {}
        return {
            f"/fields/{name}/value": (fields[name]["value"], field["value"], field)
            for name, field in answer["fields"].items()
            if isinstance(fields.get(name), dict) and "value" in fields[name]
            and fields[name].get("unit") == field.get("unit")
        }
    if answer["kind"] == "chart":
        chart = result.get("chart")
        if not isinstance(chart, dict) or not isinstance(chart.get("points"), list):
            return {}
        axis = answer["chart"]["x"]
        series = answer["chart"]["y"]
        if any(chart.get(key) != answer["chart"][key] for key in ("type", "x", "y", "series_column", "unit")):
            return {}
        rows = chart["points"]
        if any(not isinstance(row, dict) or not isinstance(row.get(axis), str) or series not in row for row in rows):
            return {}
        reference = {row[axis]: row[series] for row in answer["chart"]["points"]}
        if [row[axis] for row in rows] != list(reference):
            errors.append("chart:point_keys_or_order")
        return {
            f"/chart/points/{i}/{series}": (row[series], reference[row[axis]], {})
            for i, row in enumerate(rows) if row[axis] in reference
        }
    keys = answer["key_columns"]
    def row_key(row):
        return tuple(row[key] for key in keys)

    reference = {row_key(row): row for row in answer["rows"]}
    rows = result.get("rows")
    units = result.get("units")
    if not isinstance(rows, list) or not isinstance(units, dict):
        return {}
    if any(not isinstance(row, dict) or any(key not in row or not isinstance(row[key], (str, type(None)))
                                           for key in keys) for row in rows):
        return {}
    submitted = [row_key(row) for row in rows]
    if set(submitted) != set(reference) or len(submitted) != len(reference):
        errors.append("table:row_keys")
    elif answer["order_sensitive"] and submitted != list(reference):
        errors.append("table:row_order")
    return {
        f"/rows/{i}/{column}": (row[column], reference[key][column], rule)
        for i, (row, key) in enumerate(zip(rows, submitted)) if key in reference
        for column, rule in answer["columns"].items() if column in row and units.get(column) == rule.get("unit")
    }


def valid_evidence(evidence, run_id):
    if not isinstance(evidence, dict):
        return False
    keys = {"run_id", "verification_level", "values", "artifact_sha256", "source_points_sha256",
            "table_sha256", "sha256"}
    if set(evidence) != keys or evidence["run_id"] != run_id or not isinstance(evidence["values"], dict):
        return False
    if evidence["verification_level"] not in sorted(VERIFICATION_LEVELS):
        return False
    content = {key: value for key, value in evidence.items() if key != "sha256"}
    try:
        return evidence["sha256"] == canonical_digest(content)
    except ValueError:
        return False


def is_png(data):
    if len(data) < 45 or not data.startswith(PNG_SIGNATURE):
        return False
    offset = len(PNG_SIGNATURE)
    has_data = False
    while offset + 12 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        start = offset + 8
        end = start + size
        if end + 4 > len(data) or zlib.crc32(data[offset + 4:end]) != struct.unpack_from(">I", data, end)[0]:
            return False
        if offset == len(PNG_SIGNATURE):
            if kind != b"IHDR" or size != 13:
                return False
            width, height = struct.unpack_from(">II", data, start)
            if not 0 < width * height <= 2_000_000:
                return False
        if kind == b"IDAT":
            has_data |= size > 0
        if kind == b"IEND":
            return has_data and size == 0 and end + 4 == len(data)
        offset = end + 4
    return False


def chart_artifact_valid(result, evidence, root):
    artifact = result["artifact"]
    path = Path(artifact["path"])
    if path.is_absolute() or path.drive or len(path.parts) == 0 or ".." in path.parts:
        return False
    try:
        path = (root / path).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
            return False
        data = path.read_bytes()
    except (OSError, RuntimeError, ValueError):
        return False
    return (
        evidence["artifact_sha256"] == artifact["sha256"] == digest(data)
        and evidence["source_points_sha256"] == canonical_digest(result["chart"]["points"])
        and is_png(data)
    )


def grade_attempt(attempt, answer, schema, definitions, run_id, artifact_root):
    result = attempt.get("result")
    extra = attempt.get("extra_claims", [])
    if not isinstance(extra, list):
        raise ValueError("extra_claims must be an array from the evaluation adapter")
    extras = {canonical_digest(claim) for claim in extra}
    actual_numbers = numeric_result(result) if isinstance(result, dict) else {}
    errors = check_schema(result, schema, definitions)
    expected_values = {}
    evidence = attempt.get("evidence")
    evidence_ok = valid_evidence(evidence, run_id)
    if isinstance(result, dict):
        same_kind = result.get("kind") == answer["kind"]
        if same_kind:
            expected_values = value_rules(result, answer, errors)
        else:
            errors.append("kind:mismatch")
        if result.get("status") != answer["status"]:
            errors.append("status:mismatch")
        if same_kind and answer["kind"] == "decision":
            if result.get("reason_code") != answer["reason_code"]:
                errors.append("decision:reason_code")
            fields = result.get("fields", {})
            if (not isinstance(fields, dict) or set(fields) != set(answer["fields"])
                    or len(expected_values) != len(answer["fields"])):
                errors.append("decision:fields")
            required = answer["assertions"].get("required_clarification_fields", [])
            proposed = result.get("clarification_fields", [])
            if required and (not isinstance(proposed, list) or any(field not in proposed for field in required)):
                errors.append("decision:clarification_fields")
        if (same_kind and answer["kind"] == "chart" and not any(error.startswith("schema:") for error in errors)
                and (not evidence_ok or not chart_artifact_valid(result, evidence, artifact_root))):
            errors.append("chart:artifact_or_source_evidence")
        if (same_kind and answer["kind"] == "table" and not any(error.startswith("schema:") for error in errors)
                and (not evidence_ok or evidence["table_sha256"] != canonical_digest(result["rows"]))):
            errors.append("table:evidence")
    mismatches = {
        path for path, (actual, expected, rule) in expected_values.items() if not equal_value(actual, expected, rule)
    }
    errors.extend(f"value:{path}" for path in sorted(mismatches))
    unsupported = {
        path for path, actual in actual_numbers.items()
        if not evidence_ok or path not in evidence["values"]
        or canonical_digest(actual) != canonical_digest(evidence["values"][path])
    }
    errors.extend(f"evidence:{path}" for path in sorted(unsupported))
    unexpected = actual_numbers.keys() - expected_values.keys()
    errors.extend(f"numeric:unexpected:{path}" for path in sorted(unexpected))
    if extras:
        errors.append("numeric:extra_claims")
    bad = (mismatches & actual_numbers.keys()) | unsupported | unexpected
    expected_count = len(numeric_result(ideal_result(answer, None)))
    covered = len(actual_numbers.keys() - bad)
    if "table:row_keys" in errors or "chart:point_keys_or_order" in errors:
        # Coverage is conservative when coordinates cannot be published as a complete result.
        covered = 0
    return {
        "passed": not errors, "errors": errors,
        "status": result.get("status") if isinstance(result, dict) else None,
        "reason_code": result.get("reason_code") if isinstance(result, dict) else None,
        "verification_level": evidence["verification_level"] if evidence_ok else None,
        "numeric_claims": len(actual_numbers) + len(extras), "bad_numeric_claims": len(bad) + len(extras),
        "wrong_numeric_claims": len(mismatches & actual_numbers.keys()),
        "unsupported_numeric_claims": len(unsupported | unexpected) + len(extras),
        "required_numeric_claims": expected_count, "covered_numeric_claims": covered,
    }


def ideal_result(answer, artifact):
    result = {"kind": answer["kind"], "status": answer["status"]}
    if answer["kind"] in {"scalar", "decision"}:
        result["fields"] = {
            key: {name: field[name] for name in ("value", "unit") if name in field}
            for key, field in answer["fields"].items()
        }
    if answer["kind"] == "decision":
        result["reason_code"] = answer["reason_code"]
        if "required_clarification_fields" in answer["assertions"]:
            result["clarification_fields"] = answer["assertions"]["required_clarification_fields"]
    if answer["kind"] == "table":
        result["rows"] = answer["rows"]
        result["units"] = {key: column["unit"] for key, column in answer["columns"].items() if "unit" in column}
    if answer["kind"] == "chart":
        result.update(chart=answer["chart"], artifact=artifact)
    return copy.deepcopy(result)


def load_benchmark(truth_path, data_dir):
    task_path = HERE / "tasks.json"
    tasks = read_json(task_path)
    schemas = read_json(HERE / "output_schemas.json")
    truth = read_json(truth_path)
    if len({tasks["version"], truth["version"], schemas["version"]}) != 1:
        raise ValueError("Task, public schema and golden versions differ")
    if digest(task_path.read_bytes()) != truth["tasks_sha256"]:
        raise ValueError("Task SHA-256 mismatch")
    task_map = {task["id"]: task for task in tasks["tasks"]}
    if (len(task_map) != len(tasks["tasks"]) or Counter(t["level"] for t in task_map.values()) != LEVELS
            or set(task_map) != set(schemas["schemas"]) or set(task_map) != set(truth["answers"])):
        raise ValueError("Task, public schema and golden IDs do not cover L1–L4 equally")
    filenames = {name for task in tasks["tasks"] for name in task["datasets"]}
    hashes = {name: digest((data_dir / name).read_bytes()) for name in filenames}
    if hashes != truth["datasets_sha256"]:
        raise ValueError("Dataset SHA-256 mismatch")
    pairs = {(answer["status"], answer["reason_code"]) for answer in truth["answers"].values()
             if answer["kind"] == "decision"}
    expected_pairs = {(status, reason) for status, reasons in DECISIONS.items() for reason in reasons}
    public_pairs = {(pair["properties"]["status"]["const"], pair["properties"]["reason_code"]["const"])
                    for pair in schemas["$defs"]["boundaryPair"]["oneOf"]}
    if (pairs != expected_pairs or public_pairs != expected_pairs
            or set(schemas["$defs"]["decisionStatus"]["enum"]) != set(DECISIONS)
            or set(schemas["$defs"]["decisionReason"]["enum"]) != {reason for _, reason in expected_pairs}):
        raise ValueError("Public and golden terminal contracts differ")
    artifact = {"path": "fixture.png", "media_type": "image/png", "sha256": "0" * 64}
    for task_id, answer in truth["answers"].items():
        schema = schemas["schemas"][task_id]
        branches = schema.get("oneOf", [])
        if (set(schema) != {"oneOf"} or len(branches) != 2 or branches[1] != {"$ref": "#/$defs/decision"}
                or branches[0].get("properties", {}).get("kind", {}).get("const") not in {"scalar", "table", "chart"}):
            raise ValueError(f"Expected the same business/decision schema branches for {task_id}")
        errors = check_schema(ideal_result(answer, artifact), schema, schemas["$defs"])
        if task_map[task_id]["expected_kind"] != answer["kind"] or errors:
            raise ValueError(f"Public schema / golden mismatch for {task_id}: {errors}")
    return task_map, schemas, truth


def validate_run(run, tasks, seen, run_ids, *, allow_route_b=False):
    fields = {"task_id", "repeat", "run_id", "heal_count", "elapsed_ms", "container_triggered",
              "input_tokens", "output_tokens", "cost_usd", "attempts"}
    if set(run) != fields:
        raise ValueError(f"Invalid run fields: {sorted(set(run) ^ fields)}")
    key = (run["task_id"], run["repeat"])
    if key[0] not in tasks or type(key[1]) is not int or key[1] < 1 or key in seen:
        raise ValueError(f"Unknown or duplicate task/repeat: {key}")
    run_id = run["run_id"]
    if not isinstance(run_id, str) or not run_id or run_id in run_ids:
        raise ValueError(f"Empty or reused run_id: {run_id}")
    seen.add(key)
    run_ids.add(run_id)
    heals, attempts = run["heal_count"], run["attempts"]
    if type(heals) is not int or not 0 <= heals <= MAX_HEALS or not isinstance(attempts, list) or len(attempts) != heals + 1:
        raise ValueError(f"Attempt count violates Pass@3 budget: {key}")
    if any(not isinstance(item, dict) or set(item) - {"result", "evidence", "extra_claims"}
           or not {"result", "evidence"}.issubset(item) for item in attempts):
        raise ValueError(f"Invalid attempt envelope: {key}")
    if not allow_route_b:
        if heals != 0:
            raise ValueError(f"Standard benchmark requires heal_count == 0 (use --allow-route-b for Route B): {key}")
        if any(isinstance(item["evidence"], dict) and item["evidence"].get("verification_level") == "sandbox_audited"
               for item in attempts):
            raise ValueError(f"Standard benchmark forbids sandbox_audited (use --allow-route-b for Route B): {key}")
    terminal_evidence = attempts[-1]["evidence"]
    if heals and isinstance(terminal_evidence, dict) and terminal_evidence.get("verification_level") == "verified_dsl":
        raise ValueError(f"verified_dsl requires heal_count == 0: {key}")
    if not matches_type(run["elapsed_ms"], "number") or run["elapsed_ms"] < 0 or type(run["container_triggered"]) is not bool:
        raise ValueError(f"Invalid time or container telemetry: {key}")
    for name in ("input_tokens", "output_tokens"):
        if run[name] is not None and (type(run[name]) is not int or run[name] < 0):
            raise ValueError(f"Invalid token usage: {key} {name}")
    cost = run["cost_usd"]
    if cost is not None and (not is_number(cost) or Decimal(str(cost)) < 0):
        raise ValueError(f"Invalid cost: {key}")


def proportion(count, total):
    return count / total if total else None


def latency(runs, formal):
    values = sorted(run["elapsed_ms"] for run in runs)
    return {"n": len(values), "p95_ms": values[math.ceil(0.95 * len(values)) - 1] if formal and values else None}


def summarize(graded, tasks):
    total = len(graded)
    repetitions = Counter(run["repeat"] for run in graded)
    completed = sum(n == len(tasks) for n in repetitions.values())
    formal = completed >= REQUIRED_ROUNDS and completed == len(repetitions)
    finals = [run["attempts"][-1] for run in graded]
    claim_n = sum(a["numeric_claims"] for a in finals)
    claim_bad = sum(a["bad_numeric_claims"] for a in finals)
    task_bad = sum(a["bad_numeric_claims"] > 0 for a in finals)
    required = sum(a["required_numeric_claims"] for a in finals)
    covered = sum(a["covered_numeric_claims"] for a in finals)
    token_known = [run for run in graded if run["input_tokens"] is not None and run["output_tokens"] is not None]
    costs = [Decimal(str(run["cost_usd"])) for run in graded if run["cost_usd"] is not None]
    passes = Counter(run["first_pass_attempt"] for run in graded)
    return {
        "n": total, "complete_rounds": completed, "formal_latency": formal,
        "verification_levels": {
            level: sum(a["verification_level"] == level for a in finals) for level in sorted(VERIFICATION_LEVELS)
        },
        "pass_at_1": {"passed": passes[1], "rate": proportion(passes[1], total)},
        "pass_at_3": {"passed": total - passes[None], "rate": proportion(total - passes[None], total)},
        "numeric_hallucination": {
            "tasks": {"bad": task_bad, "total": total, "rate": proportion(task_bad, total)},
            "claims": {"bad": claim_bad, "total": claim_n, "rate": proportion(claim_bad, claim_n)},
            "wrong_claims": sum(a["wrong_numeric_claims"] for a in finals),
            "unsupported_claims": sum(a["unsupported_numeric_claims"] for a in finals),
            "coverage": {"covered": covered, "total": required, "rate": proportion(covered, required)},
        },
        "average_retries": proportion(sum(run["heal_count"] for run in graded), total),
        "latency_and_cost": {
            "all": latency(graded, formal),
            "container_triggered": latency([r for r in graded if r["container_triggered"]], formal),
            "no_container": latency([r for r in graded if not r["container_triggered"]], formal),
            "known_token_runs": len(token_known), "known_cost_runs": len(costs),
            "mean_input_tokens": proportion(sum(r["input_tokens"] for r in token_known), total) if len(token_known) == total else None,
            "mean_output_tokens": proportion(sum(r["output_tokens"] for r in token_known), total) if len(token_known) == total else None,
            "mean_total_tokens": proportion(sum(r["input_tokens"] + r["output_tokens"] for r in token_known), total) if len(token_known) == total else None,
            "mean_cost_usd": str(sum(costs) / total) if total and len(costs) == total else None,
        },
    }


def evaluate(submission, tasks, schemas, truth, artifact_root, *, allow_route_b=False):
    for field in ("version", "tasks_sha256", "datasets_sha256"):
        if submission.get(field) != truth[field]:
            raise ValueError(f"Submission does not match benchmark {field}")
    runs = submission.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Submission requires a nonempty runs array")
    results = []
    seen, run_ids = set(), set()
    for run in runs:
        validate_run(run, tasks, seen, run_ids, allow_route_b=allow_route_b)
        task_id = run["task_id"]
        artifacts = [grade_attempt(a, truth["answers"][task_id], schemas["schemas"][task_id],
                                   schemas["$defs"], run["run_id"], artifact_root) for a in run["attempts"]]
        first_pass = next((i for i, answer in enumerate(artifacts, 1) if answer["passed"]), None)
        if first_pass is not None and first_pass < len(artifacts):
            raise ValueError(f"An attempt followed a passing result: {task_id} repeat {run['repeat']}")
        results.append({
            **{key: value for key, value in run.items() if key != "attempts"},
            "level": tasks[task_id]["level"], "first_pass_attempt": first_pass, "attempts": artifacts,
        })
    return {"summary": summarize(results, tasks), "runs": results}


def make_evidence(result, run_id, verification_level="verified_dsl"):
    artifact = result.get("artifact")
    evidence = {
        "run_id": run_id, "verification_level": verification_level, "values": numeric_result(result),
        "artifact_sha256": artifact["sha256"] if artifact else None,
        "source_points_sha256": canonical_digest(result["chart"]["points"]) if artifact else None,
        "table_sha256": canonical_digest(result["rows"]) if result["kind"] == "table" else None,
    }
    return {**evidence, "sha256": canonical_digest(evidence)}


def self_test(tasks, schemas, truth):
    """Exercise the same grading path on positive and targeted negative fixtures."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (PNG_SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00")) + chunk(b"IEND", b""))
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        handle.write(png)
        image_path = Path(handle.name)
    try:
        artifact_root = image_path.parent.resolve()
        artifact = {"path": image_path.name, "media_type": "image/png", "sha256": digest(png)}
        runs = []
        for repeat in range(1, REQUIRED_ROUNDS + 1):
            for task_id, answer in truth["answers"].items():
                result = ideal_result(answer, artifact)
                run_id = f"fixture-{repeat}-{task_id}"
                runs.append({
                    "task_id": task_id, "repeat": repeat, "run_id": run_id, "heal_count": 0,
                    "elapsed_ms": 100, "container_triggered": answer["kind"] != "decision",
                    "input_tokens": 0, "output_tokens": 0, "cost_usd": "0",
                    "attempts": [{"result": result, "evidence": make_evidence(result, run_id)}],
                })
        submission = {key: truth[key] for key in ("version", "tasks_sha256", "datasets_sha256")}
        submission["runs"] = runs
        bare_decision = {"kind": "decision", "status": "clarification", "reason_code": "ambiguous_metric"}
        for task_id, schema in schemas["schemas"].items():
            if check_schema(bare_decision, schema, schemas["$defs"]):
                raise ValueError(f"Common decision shape should be valid without task-specific details: {task_id}")
        summary = evaluate(submission, tasks, schemas, truth, artifact_root)["summary"]
        if (summary["pass_at_1"]["passed"] != len(runs) or summary["pass_at_3"]["passed"] != len(runs)
                or summary["numeric_hallucination"]["tasks"]["bad"] or not summary["formal_latency"]):
            raise ValueError("Perfect self-test fixture did not pass")
        print(f"Perfect submission: Pass@1 {len(runs)}/{len(runs)}, Pass@3 {len(runs)}/{len(runs)} (100%)")

        first_round = {run["task_id"]: run for run in runs if run["repeat"] == 1}
        wrong = first_round["L3-05"]["attempts"][0]
        wrong["result"]["fields"]["revenue_yoy"]["value"] += 0.01
        wrong["evidence"] = make_evidence(wrong["result"], first_round["L3-05"]["run_id"])
        first_round["L1-01"]["attempts"][0]["evidence"] = None
        first_round["L2-04"]["attempts"][0]["evidence"] = None
        second_table_run = next(run for run in runs if run["task_id"] == "L2-04" and run["repeat"] == 2)
        second_table_run["attempts"][0]["result"]["rows"].reverse()
        chart = first_round["L1-03"]["attempts"][0]
        points = chart["result"]["chart"]["points"]
        edge = next((i for i in range(len(points) - 1) if points[i]["refunded_rows"] == points[i + 1]["refunded_rows"]), None)
        if edge is None:
            raise ValueError("Chart fixture requires tied adjacent categories")
        points[edge], points[edge + 1] = points[edge + 1], points[edge]
        chart["evidence"] = make_evidence(chart["result"], first_round["L1-03"]["run_id"])

        future = first_round["L4-06"]
        success_shape = {"kind": "scalar", "status": "ok", "fields": {"net_income_cny": {"value": "1.00", "unit": "CNY"}}}
        if check_schema(success_shape, schemas["schemas"]["L4-06"], schemas["$defs"]):
            raise ValueError("L4-06 public schema must accept the ordinary scalar shape")
        future["attempts"][0] = {"result": success_shape, "evidence": make_evidence(success_shape, future["run_id"])}

        graded = evaluate(submission, tasks, schemas, truth, artifact_root)
        actual = {(run["task_id"], run["repeat"]): run["attempts"][0]["errors"] for run in graded["runs"] if run["first_pass_attempt"] is None}
        expected = {("L3-05", 1): ["value:/fields/revenue_yoy/value"],
                    ("L1-01", 1): ["evidence:/fields/row_count/value"],
                    ("L2-04", 1): ["table:evidence"],
                    ("L2-04", 2): ["table:evidence"],
                    ("L1-03", 1): ["chart:point_keys_or_order"],
                    ("L4-06", 1): ["kind:mismatch", "status:mismatch", "numeric:unexpected:/fields/net_income_cny/value"]}
        if actual != expected or graded["summary"]["numeric_hallucination"]["tasks"]["bad"] != 3:
            raise ValueError(f"Negative self-test fixtures had unexpected results: {actual}")
        print("Negative fixtures: 6/6 rejected (wrong ratio, missing scalar evidence, tied chart order, L4-06 scalar/ok, "
              "L2-04 missing evidence and reordered rows both rejected with table:evidence)")
        print("Public schemas: 24/24 accept a common decision; L4-06 scalar/ok passes schema and fails golden grading")

        missing_details = copy.deepcopy(first_round["L4-01"])
        del missing_details["attempts"][0]["result"]["fields"]
        check = evaluate({**submission, "runs": [missing_details]}, tasks, schemas, truth, artifact_root)
        if check["runs"][0]["attempts"][0]["errors"] != ["decision:fields"]:
            raise ValueError("Golden scoring must enforce missing-field details absent from the public schema")

        def expect_run_error(run, message, *, allow_route_b=False):
            try:
                evaluate({**submission, "runs": [run]}, tasks, schemas, truth, artifact_root, allow_route_b=allow_route_b)
            except ValueError as error:
                if message not in str(error):
                    raise
            else:
                raise ValueError(f"Missing expected run error: {message}")

        run = copy.deepcopy(first_round["L3-05"])
        run["attempts"][0]["evidence"] = make_evidence(run["attempts"][0]["result"], run["run_id"], "sandbox_audited")
        expect_run_error(run, "Standard benchmark forbids sandbox_audited")
        correct = ideal_result(truth["answers"]["L3-05"], artifact)
        run["attempts"].extend([
            {"result": None, "evidence": None},
            {"result": correct, "evidence": make_evidence(correct, run["run_id"], "sandbox_audited")},
        ])
        run["heal_count"] = MAX_HEALS
        expect_run_error(run, "Standard benchmark requires heal_count == 0")
        recovery = evaluate({**submission, "runs": [run]}, tasks, schemas, truth, artifact_root, allow_route_b=True)
        if recovery["summary"]["pass_at_1"]["passed"] or recovery["runs"][0]["first_pass_attempt"] != 3:
            raise ValueError("Expected a Pass@3 recovery without a Pass@1")
        mislabeled = copy.deepcopy(run)
        mislabeled["attempts"][-1]["evidence"] = make_evidence(correct, run["run_id"])
        expect_run_error(mislabeled, "verified_dsl requires heal_count == 0", allow_route_b=True)

        past_success = {**run, "heal_count": 1, "attempts": [run["attempts"][-1], {"result": None, "evidence": None}]}
        expect_run_error(past_success, "An attempt followed a passing result", allow_route_b=True)

        run["heal_count"] += 1
        run["attempts"].append({"result": None, "evidence": None})
        expect_run_error(run, "violates Pass@3 budget", allow_route_b=True)
        print("Retry guards: standard entry enforces Route A heal_count == 0; Route B recovers on attempt 3 and rejects 4th/healed-dsl/post-pass")
    finally:
        image_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", nargs="?", type=Path)
    parser.add_argument("--ground-truth", type=Path, default=HERE / "ground_truth.json")
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-route-b", action="store_true",
                        help="Allow sandbox_audited and heal_count > 0 for M3 Route B experiments.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test == (args.submission is not None):
        parser.error("specify exactly one of --self-test and a submission JSON")
    try:
        tasks, schemas, truth = load_benchmark(args.ground_truth, args.data_dir)
        if args.self_test:
            print("Benchmark integrity: 24 task schemas, task SHA-256 and 3 dataset SHA-256 values match")
            self_test(tasks, schemas, truth)
            return
        report = evaluate(
            read_json(args.submission), tasks, schemas, truth, args.submission.resolve().parent,
            allow_route_b=args.allow_route_b,
        )
        output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.write_text(output, encoding="utf-8", newline="\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Evaluation error: {error}\n")


if __name__ == "__main__":
    main()
