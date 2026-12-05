"""Archive one M3 round, then score it with the frozen benchmark/evaluate.py.

Default: offline M3FixturePlanner. --live additionally requires AGENT_LLM_ENABLED=true
in the process environment. Neither mode uses a dotenv file.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_app.budget import CompatRetryableError, TransportRetryableError
from agent_app.eval_adapter import M3_TASK_IDS, _benchmark_inputs, _benchmark_round, _experiment_manifest, build_run_entry
from agent_app.llm.client import OpenAICompatibleClient, contains_secret, extract_json_object, LlmResponseFormatError
from agent_app.llm.config import LlmSettings, build_budget_config, load_llm_settings
from agent_app.llm.narrator import PostPublicationNarrator
from agent_app.llm.planner import OpenAICompatiblePlanner, parse_plan_proposal
from agent_app.planner.fixtures import M3FixturePlanner
from agent_app.planner.service import safe_plan_feedback
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.schemas import CompletedAnswer
from agent_app.storage.db import RunStore


def extract_task_public_schema(schemas_doc: dict, task_id: str) -> dict:
    """Use the same compact public output contract as the original live v1 round."""
    def resolve(schema):
        while "$ref" in schema:
            schema = schemas_doc["$defs"][schema["$ref"].removeprefix("#/$defs/")]
        return schema

    def field(value_schema, unit_schema):
        schema = resolve(value_schema)
        value_type = schema["type"]
        types = value_type if isinstance(value_type, list) else [value_type]
        decimal_pattern = "^-?(0|[1-9][0-9]*)([.][0-9]+)?$"
        result = {"type": "|".join(
            "decimal" if t == "string" and schema.get("pattern") == decimal_pattern else t for t in types
        )}
        if unit_schema:
            unit = resolve(unit_schema)
            result["unit"] = unit.get("const", unit.get("type"))
        return result

    props = schemas_doc["schemas"][task_id]["oneOf"][0]["properties"]
    kind = props["kind"]["const"]
    contract = {"kind": kind, "or_decision": True}
    if kind == "scalar":
        contract["fields"] = {}
        for name, schema in props["fields"]["properties"].items():
            fields = resolve(schema)["properties"]
            contract["fields"][name] = field(fields["value"], fields.get("unit"))
    elif kind == "table":
        units = props["units"]["properties"]
        contract["columns"] = {
            name: field(schema, units.get(name)) for name, schema in props["rows"]["items"]["properties"].items()
        }
    elif kind == "chart":
        contract["chart"] = {key: props["chart"]["properties"][key]["const"] for key in ("type", "x", "y", "unit")}
    return contract


class BenchmarkSchemaPlanner(OpenAICompatiblePlanner):
    def __init__(self, client, settings, task_schema, *, feedback_mode="field"):
        super().__init__(client, settings)
        self.task_schema = task_schema
        self.feedback_mode = feedback_mode

    def _build_plan_messages(self, plan_in, *, retry_feedback=None, **kwargs):
        # Change only the feedback shown to the model. This also covers budget serialization.
        retry_feedback = _shown_feedback(self.feedback_mode, retry_feedback)
        approval_id, messages = super()._build_plan_messages(plan_in, retry_feedback=retry_feedback, **kwargs)
        data = json.loads(messages[1]["content"])
        data["output_schema"] = self.task_schema
        messages[1]["content"] = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return approval_id, messages


def _shown_feedback(mode, feedback):
    if mode == "legacy" and (feedback or "").startswith("SCHEMA_INVALID:"):
        return safe_plan_feedback("SCHEMA_INVALID")
    return feedback


def _write(path, value):
    """Replace only complete JSON, so an interrupted round keeps its last checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")
    temp.replace(path)


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Attempts:
    """One record per dispatch. Budget checks that block a request never create one."""

    def __init__(self, path: Path):
        self.path = path
        self.records = []
        self.lock = Lock()
        self.closed = False
        _write(self.path, [])

    def begin(self, retry_index, retry_feedback):
        with self.lock:
            row = {
                "retry_index": retry_index, "retry_feedback": retry_feedback, "proposal_text": None,
                "response_state": "pending", "finish_reason": None, "error_code": None, "usage": None,
            }
            if not self.closed:
                self.records.append(row)
                _write(self.path, self.records)
            return row

    def update(self, row, **fields):
        with self.lock:
            if not self.closed:
                row.update(fields)
                _write(self.path, self.records)

    def finish(self, trace_path):
        events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
        with self.lock:
            self.closed = True
            for event in events:
                if event["state"] != "PLAN" or event["event"] != "exit" or event["status"] == "completed":
                    continue
                # Compare the last actual dispatch in this planning step. A compatibility
                # or transport retry may have made earlier HTTP calls at the same index.
                row = next((r for r in reversed(self.records)
                            if r["retry_index"] == event["plan_retry_count"]), None)
                if row and row.get("error_code") is None and event.get("model_call_count", 0):
                    row["error_code"] = event["reason_code"]
            for row in self.records:
                if row["response_state"] == "pending":
                    row["response_state"] = "no_response_before_deadline"
            _write(self.path, self.records)


class RecordingClient:
    """Capture only the model's proposal and usage; never persist headers or HTTP bodies."""

    def __init__(self, client, attempts: Attempts, secret: str):
        self.client = client
        self.attempts = attempts
        self.secret = secret

    def chat(self, messages, **kwargs):
        data = json.loads(messages[1]["content"])
        row = self.attempts.begin(data.get("retry_index", 0), data.get("retry_feedback"))
        try:
            response = self.client.chat(messages, **kwargs)
        except Exception as exc:
            transport = isinstance(exc, (TransportRetryableError, CompatRetryableError))
            self.attempts.update(row, response_state="no_proposal", error_code="TRANSPORT_RETRY" if transport else None)
            raise
        content = response.content
        secret_found = contains_secret(content, self.secret)
        if not secret_found and self.secret:
            try:
                decoded = extract_json_object(content)
            except LlmResponseFormatError:
                pass
            else:
                secret_found = contains_secret(json.dumps(decoded, ensure_ascii=False), self.secret)
        reason = response.finish_reason
        self.attempts.update(
            row, response_state="redacted" if secret_found else "received",
            proposal_text=None if secret_found else content, usage=asdict(response.usage),
            finish_reason=reason if reason in {"length", "stop", "content_filter", "tool_calls"} else None,
        )
        return response


class RecordingFixture(M3FixturePlanner):
    def __init__(self, attempts, *, inject_fault, feedback_mode):
        super().__init__()
        self.attempts = attempts
        self.inject_fault = inject_fault
        self.feedback_mode = feedback_mode

    def propose_plan(self, plan_in, *, retry_feedback=None, retry_index=0):
        retry_feedback = _shown_feedback(self.feedback_mode, retry_feedback)
        row = self.attempts.begin(retry_index, retry_feedback)
        proposal = super().propose_plan(plan_in, retry_feedback=retry_feedback, retry_index=retry_index)
        if self.inject_fault and retry_index == 0:
            # Send the same malformed proposal through the production parser in both arms.
            payload = proposal.model_dump(mode="json")
            if payload["route"] == "decision":
                del payload["decision"]["reason_code"]
            else:
                del payload["result"]["source"]
            self.attempts.update(row, proposal_text=json.dumps(payload, ensure_ascii=False), response_state="fixture")
            return parse_plan_proposal(payload)[0]
        self.attempts.update(row, proposal_text=proposal.model_dump_json(), response_state="fixture")
        return proposal


def _settings(live):
    if not live:
        return LlmSettings(enabled=False)
    if os.environ.get("AGENT_LLM_ENABLED", "").strip().lower() != "true":
        raise ValueError("--live also requires AGENT_LLM_ENABLED=true in the process environment")
    return load_llm_settings(env_file=Path(os.devnull))


def _one_task(task_id, *, round_number, archive, work, executor, store, image_id, tasks, metadata,
              schemas, settings, budget, client, feedback_mode, fault_ids):
    task_dir = archive / "tasks" / task_id
    calls = Attempts(task_dir / "attempts.json")
    if settings.enabled:
        schema = extract_task_public_schema(schemas, task_id)
        recording = RecordingClient(client, calls, settings.api_key)
        planner = BenchmarkSchemaPlanner(recording, settings, schema, feedback_mode=feedback_mode)
    else:
        planner = RecordingFixture(calls, inject_fault=task_id in fault_ids, feedback_mode=feedback_mode)
    (_, outcome), = _benchmark_round(
        [task_id], tasks, metadata, planner, executor=executor, store=store, image_id=image_id,
        benchmark_dir=ROOT / "benchmark", inputs_root=work / "inputs", published_root=work / "published",
        logs_root=work / "logs", max_plan_retries=2, max_heals=0, budget_config=budget,
    )
    calls.finish(outcome.trace_path)
    trace_path = task_dir / "trace.jsonl"
    shutil.copyfile(outcome.trace_path, trace_path)
    entry = build_run_entry(outcome, task_id=task_id, repeat=round_number, submission_dir=task_dir)
    _write(task_dir / "submission.json", {**metadata, "runs": [entry]})
    # The official grader resolves PNG paths relative to each submission's directory.
    if (task_dir / "artifacts").is_dir():
        shutil.copytree(task_dir / "artifacts", archive / "artifacts", dirs_exist_ok=True)
    detail = {
        "run_id": outcome.run_id, "status": outcome.status,
        "failure_code": outcome.failure.code if outcome.failure else None,
        "plan_retries": outcome.plan_retry_count,
        "trace_sha256": _digest(trace_path),
        "attempts_sha256": _digest(calls.path), "submission_sha256": _digest(task_dir / "submission.json"),
    }
    if outcome.failure and outcome.failure.code == "BUDGET_EXHAUSTED":
        detail["budget_reason"] = outcome.failure.hint
    if (settings.enabled and settings.narrate and outcome.bundle is not None
            and isinstance(outcome.answer, CompletedAnswer)):
        question = next(t["question"] for t in tasks["tasks"] if t["id"] == task_id)
        result = PostPublicationNarrator(client, settings).narrate(
            run_id=outcome.run_id, route="dsl", question=question, answer=outcome.answer,
            bundle=outcome.bundle, store=store, budget_config=budget,
        )
        detail["narration"] = {
            "grounded": result.grounded if result is not None else None,
            "calls": [{key: row[key] for key in ("input_tokens", "output_tokens", "cost_usd", "status")}
                      for row in store.get_run_model_usage(outcome.run_id)["rows"] if row["stage"] == "NARRATE"],
        }
    return entry, detail


def run_round(archive, settings, *, round_number=1, feedback_mode="field", fault_ids=()):
    archive = archive.resolve()
    archive.mkdir(parents=True, exist_ok=False)
    benchmark = ROOT / "benchmark"
    tasks, metadata = _benchmark_inputs(benchmark)
    schema_path = benchmark / "output_schemas.json"
    schemas = json.loads(schema_path.read_text(encoding="utf-8"))
    budget = build_budget_config(settings)
    git = ["git", "-C", str(ROOT)]
    manifest = {
        **metadata, "status": "incomplete", "round": round_number,
        "mode": "live" if settings.enabled else "fixture", "feedback_mode": feedback_mode,
        "model": settings.model if settings.enabled else "fixture",
        "provider": settings.provider_name if settings.enabled else "offline",
        "base_url_host": settings.base_url_host if settings.enabled else None,
        "temperature": settings.temperature if settings.enabled else None,
        "thinking": not settings.should_disable_thinking if settings.enabled else None,
        "narrate": bool(settings.enabled and settings.narrate), "fault_task_ids": sorted(fault_ids),
        "budget": {
            "max_call_input_tokens": budget.max_call_input_tokens, "max_call_output_tokens": budget.max_call_output_tokens,
            "max_plan_retries": 2, "max_heals": 0, "max_run_cost_usd": str(budget.max_run_cost_usd),
            "daily_max_cost_usd": str(budget.daily_max_cost_usd), "daily_max_calls": budget.daily_max_calls,
        },
        "code_commit": subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output([*git, "status", "--porcelain", "--", "src", "scripts", "benchmark", "docker"])),
        "output_schemas_sha256": _digest(schema_path), "runner_sha256": _digest(Path(__file__)),
        "image_digest": None, "tasks": {},
    }
    manifest_path = archive / "manifest.json"
    _write(manifest_path, manifest)
    entries = []
    tmp = ROOT / "tmp"
    tmp.mkdir(exist_ok=True)
    with ExitStack() as stack:
        # RunStore records staging and publication paths as well as daily usage.
        # Keep those directories as long as their ledger so startup can recover them.
        if settings.enabled:
            ledger = ROOT / "reports" / "live-runs" / "eval-ledger.sqlite"
            ledger.parent.mkdir(parents=True, exist_ok=True)
            work = ledger.parent / "runtime"
            store = RunStore(ledger)
        else:
            work = Path(stack.enter_context(TemporaryDirectory(dir=tmp, prefix="m3-")))
            store = RunStore(work / "db.sqlite")
        docker = stack.enter_context(closing(docker_client()))
        image_id = resolve_trusted_image(docker).id
        manifest["image_digest"] = image_id
        executor = stack.enter_context(SandboxExecutor(docker, store, work / "staging"))
        environment = _experiment_manifest(executor, image_id, budget)
        manifest["environment"] = {key: environment[key] for key in (
            "machine", "logical_cpus", "python_version", "docker_version", "sandbox_python_version",
            "sandbox_cpus", "sandbox_memory_bytes", "global_timeout_ms", "adapter_version", "pricing",
        )}
        manifest["environment"]["cache_policy"] = "shared_across_live_rounds" if settings.enabled else "per_fixture_round"
        _write(manifest_path, manifest)
        executor.startup_cleanup(image_id=image_id)
        client = stack.enter_context(OpenAICompatibleClient(settings)) if settings.enabled else None
        for task_id in M3_TASK_IDS:
            entry, detail = _one_task(
                task_id, round_number=round_number, archive=archive, work=work, executor=executor, store=store,
                image_id=image_id, tasks=tasks, metadata=metadata, schemas=schemas, settings=settings, budget=budget,
                client=client, feedback_mode=feedback_mode, fault_ids=fault_ids,
            )
            entries.append(entry)
            _write(archive / "submission.json", {**metadata, "runs": entries})
            manifest["tasks"][task_id] = detail
            daily_limit = detail.get("budget_reason", "").startswith("UTC daily ")
            if daily_limit:
                manifest["stop_reason"] = detail["budget_reason"]
            _write(manifest_path, manifest)
            print(f"{task_id}: {detail['status']} ({detail['plan_retries']} planning retries)", flush=True)
            if daily_limit:
                raise SystemExit(f"Daily evaluation budget exhausted in {task_id}; partial archive: {archive}")
    subprocess.run([sys.executable, str(benchmark / "evaluate.py"), str(archive / "submission.json"),
                    "--output", str(archive / "report.json")], check=True)
    manifest.update(status="complete", report_sha256=_digest(archive / "report.json"),
                    submission_sha256=_digest(archive / "submission.json"))
    _write(manifest_path, manifest)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="use the configured model instead of offline fixtures")
    parser.add_argument("--output-dir", type=Path, help="new archive directory; defaults to reports/live-runs/<run>")
    parser.add_argument("--feedback", choices=("legacy", "field"), default="field")
    parser.add_argument("--round", type=int, default=1, help="one-based repeat number in the official submission")
    parser.add_argument("--inject-fault", action="append", choices=M3_TASK_IDS, default=[],
                        help="inject a first-proposal fixture fault in this task (repeatable)")
    args = parser.parse_args()
    if args.round < 1 or (args.live and args.inject_fault):
        parser.error("--round must be positive; --inject-fault is offline only")
    try:
        settings = _settings(args.live)
    except ValueError as exc:
        parser.error(str(exc))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_dir or ROOT / "reports" / "live-runs" / f"{stamp}-{uuid4().hex[:8]}"
    print(f"Archive: {output}", flush=True)
    run_round(output, settings, round_number=args.round, feedback_mode=args.feedback, fault_ids=args.inject_fault)


if __name__ == "__main__":
    main()
