"""Build offline evaluation submissions from verified publications."""

import json
import math
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, fields
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import uuid4

from docker import DockerClient
from docker.errors import DockerException

from agent_app import config
from agent_app.budget import BudgetConfig
from agent_app.graph.m1_graph import GraphRunOutcome, run_m1_graph
from agent_app.graph.trace import audit_failure_category
from agent_app.planner.base import PlannerProvider
from agent_app.planner.fixtures import L1FixturePlanner, M2FixturePlanner, M3FixturePlanner
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.schemas import BoundaryAnswer, CompletedAnswer, EvidenceRef, PlanOut, PythonIntent, ResultManifest
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv
from agent_app.synthesize.templates import _number_value, _scalar_replay_text, synthesize_answer
from agent_app.verify.verifier import VerifiedBundle

L1_TASK_IDS = tuple(f"L1-{index:02d}" for index in range(1, 7))
L2_TASK_IDS = tuple(f"L2-{index:02d}" for index in range(1, 7))
L3_TASK_IDS = tuple(f"L3-{index:02d}" for index in range(1, 7))
L4_TASK_IDS = tuple(f"L4-{index:02d}" for index in range(1, 7))
M2_TASK_IDS = L1_TASK_IDS + L2_TASK_IDS
M3_TASK_IDS = L1_TASK_IDS + L2_TASK_IDS + L3_TASK_IDS + L4_TASK_IDS
_DEFAULT_PLAN_RETRY_FAULTS = frozenset({"L3-06", "L4-04"})
_PLAN_RETRY_VARIANTS = {"plan_retry_off": 0, "plan_retry_on": 2}
_DATASET_NAMES = ("nav_daily.csv", "retail_orders.csv", "corp_financials.csv")
_DECIMAL = re.compile(r"-?(0|[1-9][0-9]*)([.][0-9]+)?")
_PROSE_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}(?:T[0-9:.]+(?:Z|[+-][0-9:]+)?)?"
    r"|(?P<number>[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?))"
    r"(?![A-Za-z0-9_]|\.[0-9])"
)


def canonical_digest(value: object) -> str:
    return sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _pointer(parent: str, key: str | int) -> str:
    escaped = str(key).replace("~", "~0").replace("/", "~1")
    return f"{parent}/{escaped}"


def numeric_result(result: dict) -> dict[str, int | float | str]:
    values = {}

    def visit(value: object, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, _pointer(path, key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, _pointer(path, index))
        elif (
            type(value) is int
            or (type(value) is float and math.isfinite(value))
            or (isinstance(value, str) and _DECIMAL.fullmatch(value))
        ):
            values[path] = value

    for key, item in result.items():
        if key not in {"artifact", "units"}:
            visit(item, _pointer("", key))
    return values


def _evidence_keys(evidence: Sequence[EvidenceRef]) -> set[tuple[str, str, str, str]]:
    return {(ref.run_id, ref.artifact_id, ref.artifact_sha256, ref.entry_id) for ref in evidence}


def extract_extra_claims(answer: CompletedAnswer, result: dict, bundle: VerifiedBundle) -> list[dict]:
    expected = synthesize_answer(bundle)
    expected_blocks = {block.claim_id: block for block in expected.blocks}
    grounded = {Decimal(str(value)) for value in numeric_result(result).values()}
    scalar_fields = result["fields"] if result["kind"] == "scalar" else {}
    if result["kind"] == "scalar":
        # The prose retains the verified decimal even when JSON requires a float.
        grounded.update(
            Decimal(metric.canonical_value) for metric in bundle.manifest.metrics
            if metric.canonical_value is not None
        )
    elif result["kind"] == "table" and bundle.table_data is not None:
        grounded.update((Decimal(bundle.table_data["total_rows"]), Decimal(len(result["rows"]))))
    elif result["kind"] == "chart":
        grounded.add(Decimal(len(result["chart"]["points"])))

    # The expected basis includes filter operands and audited counts from the replay.
    basis_tokens = {match["number"] for match in _PROSE_NUMBER.finditer(expected_blocks["basis"].text)}
    extra: list[dict[str, str]] = []
    seen: set[str] = set()
    for block in answer.blocks:
        claim_id = block.claim_id
        if claim_id in seen:
            extra.append({"claim_id": claim_id, "reason": "duplicate_block"})
        seen.add(claim_id)

        expected_block = expected_blocks.get(claim_id)
        tokens = [token for match in _PROSE_NUMBER.finditer(block.text) if (token := match["number"]) is not None]
        if (
            not block.evidence or expected_block is None
            or _evidence_keys(block.evidence) != _evidence_keys(expected_block.evidence)
        ):
            claim = {"claim_id": claim_id, "reason": "invalid_evidence"}
            if tokens:
                extra.extend({**claim, "value": token} for token in tokens)
            else:
                extra.append(claim)
            continue

        text_mismatch = block.text != expected_block.text
        if text_mismatch and not tokens:
            extra.append({"claim_id": claim_id, "reason": "text_mismatch", "text": block.text})
        allowed_tokens = basis_tokens if claim_id == "basis" else set()
        if claim_id != "basis" and not text_mismatch:
            for ref in expected_block.evidence:
                value = scalar_fields.get(ref.entry_id, {}).get("value")
                if ref.artifact_id == bundle.published.replay_id and isinstance(value, str):
                    replay_text = _scalar_replay_text(ref.entry_id, value, len(expected_block.evidence))
                    allowed_tokens.update(match["number"] for match in _PROSE_NUMBER.finditer(replay_text))
        for token in tokens:
            if text_mismatch or (
                token not in allowed_tokens and Decimal(token.replace(",", "")) not in grounded
            ):
                extra.append({"claim_id": claim_id, "reason": "unbound_or_mismatched_claim", "value": token})

    for claim_id in expected_blocks:
        if claim_id not in seen:
            extra.append({"claim_id": claim_id, "reason": "missing_block"})
    return list({tuple(entry.items()): entry for entry in extra}.values())


def _read_verified(path: Path, expected_sha256: str) -> bytes:
    if path.resolve(strict=True) != path.absolute():
        raise ValueError(f"Published {path.name} must be a file in the publication directory")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"Published {path.name} failed its SHA-256 check")
    return data


def _scalar_fields(bundle: VerifiedBundle, manifest: ResultManifest) -> dict:
    # The manifest stores canonical numeric strings and the replay holds verified text and booleans.
    replay = json.loads(_read_verified(bundle.published_dir / "replay.json", bundle.replay_sha256))
    is_python = replay.get("route") == "python"
    plan_payload = replay["intent" if is_python else "plan"]
    if replay["run_id"] != manifest.run_id or canonical_digest(plan_payload) != manifest.plan_sha256:
        raise ValueError("Published replay plan does not match the verified manifest")
    plan = PythonIntent.model_validate(plan_payload) if is_python else PlanOut.model_validate(plan_payload)
    metrics = {metric.metric_id: metric for metric in manifest.metrics}
    fields = {}
    for field in plan.result.fields:
        if field.type in {"string", "boolean", "array"}:
            value = replay["scalar_fields"][field.field]["value"]
        else:
            value = metrics[field.field].canonical_value
            if value is not None:
                if field.type == "integer":
                    value = int(value)
                elif field.type == "number":
                    value = _number_value(value)
        entry = {"value": value}
        if field.unit is not None:
            entry["unit"] = field.unit
        fields[field.field] = entry
    return fields


def build_attempt_from_bundle(bundle: VerifiedBundle, *, task_id: str, submission_dir: Path) -> dict:
    root = bundle.published_dir
    manifest = ResultManifest.model_validate_json(_read_verified(root / "manifest.json", bundle.published.result_sha256))
    if manifest.run_id != bundle.run_id or manifest.verification_level != bundle.published.verification_level:
        raise ValueError("Published manifest does not match the verified run identity")

    chart_sha256 = points_sha256 = table_sha256 = None
    if manifest.charts:
        if re.fullmatch(r"[A-Za-z0-9_-]+", task_id) is None:
            raise ValueError("Invalid task ID for chart artifact")
        chart_record, = manifest.charts
        plot_record, = manifest.tables
        plot = json.loads(_read_verified(root / "plot-data.json", plot_record.sha256))
        chart_sha256 = chart_record.sha256
        png = _read_verified(root / "chart.png", chart_sha256)
        relative_path = f"artifacts/{task_id}_{bundle.run_id}.png"
        destination = submission_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(png)
        if sha256(destination.read_bytes()).hexdigest() != chart_sha256:
            raise ValueError("Copied chart.png failed its SHA-256 check")
        result = {
            "kind": "chart",
            "status": "ok",
            "chart": {key: plot[key] for key in ("type", "x", "y", "series_column", "unit", "points")},
            "artifact": {"path": relative_path, "media_type": "image/png", "sha256": chart_sha256},
        }
        points_sha256 = canonical_digest(result["chart"]["points"])
    elif manifest.tables:
        table_record, = manifest.tables
        table = json.loads(_read_verified(root / "table.json", table_record.sha256))
        result = {"kind": "table", "status": "ok", "rows": table["rows"], "units": table["units"]}
        table_sha256 = canonical_digest(result["rows"])
    elif manifest.boundary is not None:
        fields = _scalar_fields(bundle, manifest)
        result = {
            "kind": "decision",
            "status": manifest.boundary.status,
            "reason_code": manifest.boundary.reason_code,
            **({"fields": fields} if fields else {}),
        }
    else:
        result = {"kind": "scalar", "status": "ok", "fields": _scalar_fields(bundle, manifest)}

    evidence_body = {
        "run_id": bundle.run_id,
        "verification_level": bundle.published.verification_level,
        "values": numeric_result(result),
        "artifact_sha256": chart_sha256,
        "source_points_sha256": points_sha256,
        "table_sha256": table_sha256,
    }
    return {"result": result, "evidence": {**evidence_body, "sha256": canonical_digest(evidence_body)}}


def _build_planning_decision_attempt(answer: BoundaryAnswer) -> dict:
    fields: dict[str, dict[str, object]] = {}
    if answer.details.missing_fields:
        fields["missing_fields"] = {"value": list(answer.details.missing_fields)}
    if answer.details.matched_rows is not None:
        fields["matched_rows"] = {"value": answer.details.matched_rows, "unit": "count"}
    if answer.details.observed_fields:
        for observation in answer.details.observed_fields:
            entry: dict[str, object] = {"value": observation.value}
            if observation.unit is not None:
                entry["unit"] = observation.unit
            fields[observation.field] = entry
    result: dict[str, object] = {
        "kind": "decision",
        "status": answer.outcome.status,
        "reason_code": answer.outcome.reason_code,
    }
    if fields:
        result["fields"] = fields
    if answer.details.clarification_fields:
        result["clarification_fields"] = list(answer.details.clarification_fields)
    return {"result": result, "evidence": None}


def build_run_entry(outcome: GraphRunOutcome, *, task_id: str, repeat: int, submission_dir: Path) -> dict:
    if outcome.status == "completed" and outcome.bundle is not None:
        if outcome.run_id != outcome.bundle.run_id:
            raise ValueError("Graph run identity differs from the published bundle")
        attempt = build_attempt_from_bundle(outcome.bundle, task_id=task_id, submission_dir=submission_dir)
        if outcome.answer is None:
            attempt["extra_claims"] = [{"claim_id": "answer", "reason": "missing_answer"}]
        elif isinstance(outcome.answer, BoundaryAnswer):
            expected = synthesize_answer(outcome.bundle)
            if not isinstance(expected, BoundaryAnswer) or outcome.answer != expected:
                attempt["extra_claims"] = [{"claim_id": "boundary", "reason": "boundary_mismatch"}]
        else:
            extra = extract_extra_claims(outcome.answer, attempt["result"], outcome.bundle)
            if extra:
                attempt["extra_claims"] = extra
    elif (
        outcome.status == "completed"
        and isinstance(outcome.answer, BoundaryAnswer)
        and outcome.answer.published is None
        and (outcome.answer.outcome.status, outcome.answer.outcome.reason_code) in {
            ("refused", "missing_field"),
            ("refused", "unsupported_forecast"),
            ("clarification", "ambiguous_metric"),
        }
    ):
        attempt = _build_planning_decision_attempt(outcome.answer)
    else:
        attempt = {"result": None, "evidence": None}
    return {
        "task_id": task_id,
        "repeat": repeat,
        "run_id": outcome.run_id,
        "heal_count": outcome.heal_count,
        "elapsed_ms": outcome.elapsed_ms,
        "container_triggered": outcome.container_triggered,
        "input_tokens": outcome.input_tokens,
        "output_tokens": outcome.output_tokens,
        "cost_usd": outcome.cost_usd,
        "attempts": [{"result": None, "evidence": None} for _ in range(outcome.heal_count)] + [attempt],
    }


def _benchmark_inputs(benchmark_dir: Path) -> tuple[dict, dict]:
    raw_tasks = (benchmark_dir / "tasks.json").read_bytes()
    tasks = json.loads(raw_tasks)
    return tasks, {
        "version": tasks["version"],
        "tasks_sha256": sha256(raw_tasks).hexdigest(),
        "datasets_sha256": {
            name: sha256((benchmark_dir / "data" / name).read_bytes()).hexdigest()
            for name in _DATASET_NAMES
        },
    }


def build_submission(runs: Sequence[dict], *, benchmark_dir: Path) -> dict:
    _, metadata = _benchmark_inputs(benchmark_dir)
    return {**metadata, "runs": list(runs)}


def run_l1_benchmark(
    *,
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    benchmark_dir: Path,
    output_dir: Path,
    inputs_root: Path,
    published_root: Path,
    logs_root: Path,
    fault_task_ids: set[str] | None = None,
) -> tuple[Path, dict[str, GraphRunOutcome]]:
    return run_benchmark_suite(
        L1_TASK_IDS, L1FixturePlanner(fault_task_ids=fault_task_ids),
        executor=executor, store=store, image_id=image_id,
        benchmark_dir=benchmark_dir, output_dir=output_dir, inputs_root=inputs_root,
        published_root=published_root, logs_root=logs_root,
    )


def run_m2_benchmark(
    *,
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    benchmark_dir: Path,
    output_dir: Path,
    inputs_root: Path,
    published_root: Path,
    logs_root: Path,
    fault_task_ids: set[str] | None = None,
) -> tuple[Path, dict[str, GraphRunOutcome]]:
    return run_benchmark_suite(
        M2_TASK_IDS, M2FixturePlanner(fault_task_ids=fault_task_ids),
        executor=executor, store=store, image_id=image_id,
        benchmark_dir=benchmark_dir, output_dir=output_dir, inputs_root=inputs_root,
        published_root=published_root, logs_root=logs_root,
    )


def run_m3_benchmark(
    *,
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    benchmark_dir: Path,
    output_dir: Path,
    inputs_root: Path,
    published_root: Path,
    logs_root: Path,
    fault_task_ids: set[str] | None = None,
    repeats: int = 1,
    max_plan_retries: int = 2,
    budget_config: BudgetConfig | None = None,
) -> tuple[Path, dict[str, GraphRunOutcome]]:
    return run_benchmark_suite(
        M3_TASK_IDS, M3FixturePlanner(fault_task_ids=fault_task_ids),
        executor=executor, store=store, image_id=image_id,
        benchmark_dir=benchmark_dir, output_dir=output_dir, inputs_root=inputs_root,
        published_root=published_root, logs_root=logs_root,
        repeats=repeats, max_plan_retries=max_plan_retries, budget_config=budget_config,
    )


def run_benchmark_suite(
    task_ids: Sequence[str],
    planner: PlannerProvider,
    *,
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    benchmark_dir: Path,
    output_dir: Path,
    inputs_root: Path,
    published_root: Path,
    logs_root: Path,
    repeats: int = 1,
    max_plan_retries: int = 2,
    budget_config: BudgetConfig | None = None,
) -> tuple[Path, dict[str, GraphRunOutcome]]:
    """Write all repetitions and return the last round's outcomes keyed by task ID."""
    _validate_repeats(repeats)
    tasks, metadata = _benchmark_inputs(benchmark_dir)
    outcomes = {}
    runs = []
    for repeat in range(1, repeats + 1):
        for task_id, outcome in _benchmark_round(
            task_ids, tasks, metadata, planner, executor=executor, store=store, image_id=image_id,
            benchmark_dir=benchmark_dir, inputs_root=inputs_root, published_root=published_root,
            logs_root=logs_root, max_plan_retries=max_plan_retries, budget_config=budget_config,
        ):
            outcomes[task_id] = outcome
            runs.append(build_run_entry(outcome, task_id=task_id, repeat=repeat, submission_dir=output_dir))

    submission_path = output_dir / "submission.json"
    _write_json(submission_path, {**metadata, "runs": runs})
    return submission_path, outcomes


def _benchmark_round(
    task_ids: Sequence[str],
    tasks: dict,
    metadata: dict,
    planner: PlannerProvider,
    *,
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    benchmark_dir: Path,
    inputs_root: Path,
    published_root: Path,
    logs_root: Path,
    max_plan_retries: int,
    budget_config: BudgetConfig | None,
    max_heals: int = 2,
) -> Iterator[tuple[str, GraphRunOutcome]]:
    suite_tasks = {
        task["id"]: task for task in tasks["tasks"]
        if task["id"] in task_ids and task["level"] == task["id"].partition("-")[0]
    }
    for task_id in task_ids:
        task = suite_tasks[task_id]
        session_id = f"{task_id.lower()}_{uuid4().hex}"
        records = []
        started = monotonic()
        for filename in task["datasets"]:
            expected_hash = metadata["datasets_sha256"][filename]
            record = ingest_csv(
                benchmark_dir / "data" / filename, store, inputs_root,
                session_id=session_id, dataset_id=Path(filename).stem,
            )
            if record.sha256 != expected_hash:
                raise ValueError("Benchmark dataset changed during evaluation")
            records.append(record)
        yield task_id, run_m1_graph(
            executor=executor, store=store, image_id=image_id, planner=planner,
            session_id=session_id, question=task["question"], dataset_records=records,
            published_root=published_root, logs_root=logs_root, inputs_root=inputs_root,
            started_monotonic=started, max_plan_retries=max_plan_retries, budget_config=budget_config,
            max_heals=max_heals,
        )


def _validate_repeats(repeats: int) -> None:
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )


def _paired_rounds(variants: Sequence[str], repeats: int) -> Iterator[tuple[int, str]]:
    for repeat in range(1, repeats + 1):
        order = variants if repeat % 2 == 1 else reversed(variants)
        for variant in order:
            yield repeat, variant


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _latency_summary(runs: Sequence[dict]) -> dict:
    def group(subset: Sequence[dict]) -> dict:
        values = sorted(run["elapsed_ms"] for run in subset)
        n = len(values)
        return {
            "n": n, "p95_ms": values[math.ceil(0.95 * n) - 1] if n else None,
            "mean_ms": _rate(sum(values), n),
        }

    return {
        "all": group(runs),
        "container_triggered": group([run for run in runs if run["container_triggered"]]),
        "no_container": group([run for run in runs if not run["container_triggered"]]),
    }


def _usage_summary(runs: Sequence[dict]) -> dict:
    n = len(runs)
    sources = sorted({run["usage_source"] for run in runs if run["usage_source"] is not None})
    result = {"usage_source": sources[0] if len(sources) == 1 else "mixed" if sources else None}
    for name in ("input_tokens", "output_tokens", "cost_usd"):
        values = [Decimal(str(run[name])) for run in runs if run[name] is not None]
        result[f"known_{name}_runs"] = len(values)
        result[f"mean_{name}"] = float(sum(values) / n) if n and len(values) == n else None
    return result


def _paired_mean_delta(before: Sequence[dict], after: Sequence[dict], field: str) -> float | None:
    previous = {(run["task_id"], run["repeat"]): run[field] for run in before}
    current = {(run["task_id"], run["repeat"]): run[field] for run in after}
    if not previous or previous.keys() != current.keys():
        return None
    if None in previous.values() or None in current.values():
        return None
    differences = (Decimal(str(value)) - Decimal(str(previous[key])) for key, value in current.items())
    return float(sum(differences) / len(current))


def _usage_deltas(before: Sequence[dict], after: Sequence[dict]) -> dict:
    return {
        f"mean_{key}_delta": _paired_mean_delta(before, after, key)
        for key in ("input_tokens", "output_tokens", "cost_usd")
    }


def _evaluation_run_details(outcome: GraphRunOutcome, store: RunStore) -> dict:
    bundle = outcome.bundle
    reason = outcome.failure.code if outcome.failure else None
    if isinstance(outcome.answer, BoundaryAnswer):
        reason = outcome.answer.outcome.reason_code
    containers = []
    if outcome.trace_path.is_file():
        for line in outcome.trace_path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event["event"] == "exit" and event.get("container_id"):
                containers.append({
                    key: event.get(key) for key in (
                        "state", "attempt", "container_id", "container_exit_code", "oom", "timeout", "cleanup_confirmed",
                    )
                })
    return {
        "trace_id": outcome.trace_id, "trace_path": str(outcome.trace_path),
        "status": outcome.status, "reason_code": reason,
        "audit_failure_category": audit_failure_category(outcome.failure.code) if outcome.failure else None,
        "verification_level": bundle.published.verification_level if bundle is not None else None,
        "plan_retry_count": outcome.plan_retry_count,
        "usage_source": outcome.usage_source, "model_call_count": outcome.model_call_count,
        "containers": containers,
        "model_usage": [dict(row) for row in store.get_run_model_usage(outcome.run_id)["rows"]],
        "artifacts": [
            {key: row[key] for key in ("name", "sha256", "size_bytes")}
            for row in store.list_artifacts(outcome.run_id)
        ],
    }


def _experiment_manifest(executor: SandboxExecutor, image_id: str, budget_config: BudgetConfig | None) -> dict:
    budget = budget_config or BudgetConfig()
    repo_root = Path(__file__).resolve().parents[2]
    commit = None
    try:
        with subprocess.Popen(
            ["git", "rev-parse", "HEAD"], cwd=repo_root,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="ascii",
        ) as git:
            revision, _ = git.communicate()
            if git.returncode == 0:
                commit = revision.strip()
    except OSError:
        pass
    git_dirty = None
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_root,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
        )
        if status.returncode == 0:
            git_dirty = bool(status.stdout)
    except OSError:
        pass
    docker_version = sandbox_python_version = None
    client = getattr(executor, "client", None)
    if isinstance(client, DockerClient):
        try:
            docker_version = client.version().get("Version")
            image = client.images.get(image_id)
            env = image.attrs.get("Config", {}).get("Env") or []
            sandbox_python_version = next(
                (value.partition("=")[2] for value in env if value.startswith("PYTHON_VERSION=")), None,
            )
        except (DockerException, OSError):
            pass
    return {
        "experiment_id": f"eval_{uuid4().hex}",
        "image_digest": image_id,
        "python_version": platform.python_version(),
        "machine": platform.platform(),
        "processor": platform.processor() or None,
        "logical_cpus": os.cpu_count(),
        "docker_version": docker_version,
        "sandbox_python_version": sandbox_python_version,
        "sandbox_cpus": config.CPUS,
        "sandbox_memory_bytes": config.MEMORY_BYTES,
        "cache_policy": "shared_profile_cache",
        "max_concurrent_runs": 1,
        "global_timeout_ms": 180_000,
        "adapter_version": "m3_step_4",
        "code_commit": commit,
        "git_dirty": git_dirty,
        "prompt_version": "offline_v1",
        "provider": "offline",
        "model_alias": "fixture",
        "temperature": None,
        "sampling_seed_supported": False,
        "budget": {
            field.name: str(value) if isinstance(value := getattr(budget, field.name), Decimal) else value
            for field in fields(budget) if field.name != "pricing"
        },
        "pricing": [
            {"provider": provider, "model_alias": alias, "currency": "USD", "effective_date": None,
             **{key: str(value) if isinstance(value, Decimal) else value for key, value in asdict(price).items()}}
            for (provider, alias), price in sorted(budget.pricing.items())
        ],
    }


def _m3_group(runs: Sequence[dict]) -> dict:
    n = len(runs)
    passes = sum(run["first_pass_attempt"] == 1 for run in runs)
    finals = [run["attempts"][-1] for run in runs]
    tasks_bad = sum(attempt["bad_numeric_claims"] > 0 for attempt in finals)
    claims_bad = sum(attempt["bad_numeric_claims"] for attempt in finals)
    claim_n = sum(attempt["numeric_claims"] for attempt in finals)
    covered = sum(attempt["covered_numeric_claims"] for attempt in finals)
    required = sum(attempt["required_numeric_claims"] for attempt in finals)
    return {
        "n": n,
        "pass_at_1": {"passed": passes, "rate": _rate(passes, n)},
        "pass_at_3": {"passed": passes, "rate": _rate(passes, n)},
        "numeric_hallucination": {
            "tasks": {"bad": tasks_bad, "total": n, "rate": _rate(tasks_bad, n)},
            "claims": {"bad": claims_bad, "total": claim_n, "rate": _rate(claims_bad, claim_n)},
            "coverage": {"covered": covered, "total": required, "rate": _rate(covered, required)},
        },
        "latency_ms": _latency_summary(runs),
        "tokens_and_cost": _usage_summary(runs),
        "verification_levels": {
            level: sum(attempt["verification_level"] == level for attempt in finals)
            for level in ("verified_dsl", "sandbox_audited")
        },
        "heal_count_is_zero": all(run["heal_count"] == 0 for run in runs),
        "average_heals": _rate(sum(run["heal_count"] for run in runs), n),
        "unresolved_failure_categories": dict(Counter(
            run["audit_failure_category"] or "grading"
            for run in runs if run["first_pass_attempt"] is None
        )),
    }


def run_m3_paired_benchmark(
    *,
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    benchmark_dir: Path,
    output_dir: Path,
    inputs_root: Path,
    published_root: Path,
    logs_root: Path,
    repeats: int = 3,
    fault_task_ids: set[str] | None = None,
    budget_config: BudgetConfig | None = None,
) -> tuple[Path, dict]:
    """Run and officially grade paired rounds of the standard 24-task benchmark."""
    _validate_repeats(repeats)
    faults = set(_DEFAULT_PLAN_RETRY_FAULTS if fault_task_ids is None else fault_task_ids)
    if faults.difference(M3_TASK_IDS):
        raise ValueError("Unknown plan-retry fault task IDs")
    tasks, metadata = _benchmark_inputs(benchmark_dir)
    report_path = output_dir / "m3_paired_report.json"
    n = len(M3_TASK_IDS) * repeats
    report = {
        "manifest": {
            **_experiment_manifest(executor, image_id, budget_config), **metadata,
            "answer_version": metadata["version"],
            "variants": {
                variant: {"max_plan_retries": cap, "max_heals": 0}
                for variant, cap in _PLAN_RETRY_VARIANTS.items()
            },
            "fault_task_ids": sorted(faults),
        },
        "denominator": {"tasks": len(M3_TASK_IDS), "repeats": repeats, "n": n},
        "status": "complete",
        "variants": {},
    }
    entries = {variant: [] for variant in _PLAN_RETRY_VARIANTS}
    details = {}
    try:
        for repeat, variant in _paired_rounds(tuple(_PLAN_RETRY_VARIANTS), repeats):
            for task_id, outcome in _benchmark_round(
                M3_TASK_IDS, tasks, metadata, M3FixturePlanner(fault_task_ids=faults),
                executor=executor, store=store, image_id=image_id, benchmark_dir=benchmark_dir,
                inputs_root=inputs_root, published_root=published_root, logs_root=logs_root,
                max_plan_retries=_PLAN_RETRY_VARIANTS[variant], budget_config=budget_config, max_heals=0,
            ):
                entry = build_run_entry(outcome, task_id=task_id, repeat=repeat, submission_dir=output_dir / variant)
                details[outcome.run_id] = _evaluation_run_details(outcome, store)
                entries[variant].append(entry)

        for variant, runs in entries.items():
            submission_path = output_dir / variant / "submission.json"
            official_path = output_dir / variant / "report.json"
            _write_json(submission_path, {**metadata, "runs": runs})
            subprocess.run(
                [sys.executable, str(benchmark_dir / "evaluate.py"), str(submission_path),
                 "--output", str(official_path)], check=True,
            )
            official = json.loads(official_path.read_text(encoding="utf-8"))
            graded = [{**run, **details[run["run_id"]]} for run in official["runs"]]
            report["variants"][variant] = {
                **_m3_group(graded),
                "by_level": {
                    level: _m3_group([run for run in graded if run["level"] == level])
                    for level in ("L1", "L2", "L3", "L4")
                },
                "formal_latency": official["summary"]["formal_latency"],
                "submission_path": str(submission_path),
                "official_report_path": str(official_path),
                "runs": graded,
            }
    except (Exception, KeyboardInterrupt):
        report["status"] = "incomplete"
        report["progress"] = {
            variant: {"tested": len(runs), "untested": n - len(runs)}
            for variant, runs in entries.items()
        }
        for variant, runs in entries.items():
            _write_json(output_dir / variant / "submission.json", {**metadata, "runs": runs})
            if variant not in report["variants"]:
                report["variants"][variant] = {"runs": [{**run, **details[run["run_id"]]} for run in runs]}
        _write_json(report_path, report)
        raise

    before, after = (report["variants"][variant] for variant in _PLAN_RETRY_VARIANTS)
    report["paired_deltas"] = {
        "pass_at_1_pp_delta": (after["pass_at_1"]["passed"] - before["pass_at_1"]["passed"]) * 100 / n,
        **_usage_deltas(before["runs"], after["runs"]),
    }
    _write_json(report_path, report)
    return report_path, report
