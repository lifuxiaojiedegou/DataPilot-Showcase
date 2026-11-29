"""Build offline evaluation submissions from verified publications."""

import json
import math
import re
from collections.abc import Sequence
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import uuid4

from agent_app.graph.m1_graph import GraphRunOutcome, run_m1_graph
from agent_app.planner.base import PlannerProvider
from agent_app.planner.fixtures import L1FixturePlanner, M2FixturePlanner, M3FixturePlanner
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.schemas import BoundaryAnswer, CompletedAnswer, EvidenceRef, PlanOut, ResultManifest
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv
from agent_app.synthesize.templates import _scalar_replay_text, synthesize_answer
from agent_app.verify.verifier import VerifiedBundle

L1_TASK_IDS = tuple(f"L1-{index:02d}" for index in range(1, 7))
L2_TASK_IDS = tuple(f"L2-{index:02d}" for index in range(1, 7))
L3_TASK_IDS = tuple(f"L3-{index:02d}" for index in range(1, 7))
L4_TASK_IDS = tuple(f"L4-{index:02d}" for index in range(1, 7))
M2_TASK_IDS = L1_TASK_IDS + L2_TASK_IDS
M3_TASK_IDS = L1_TASK_IDS + L2_TASK_IDS + L3_TASK_IDS + L4_TASK_IDS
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
        if (
            not block.evidence or expected_block is None
            or _evidence_keys(block.evidence) != _evidence_keys(expected_block.evidence)
        ):
            extra.append({"claim_id": claim_id, "reason": "invalid_evidence"})

        text_mismatch = expected_block is None or block.text != expected_block.text
        tokens = [token for match in _PROSE_NUMBER.finditer(block.text) if (token := match["number"]) is not None]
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
    if replay["run_id"] != manifest.run_id or canonical_digest(replay["plan"]) != manifest.plan_sha256:
        raise ValueError("Published replay plan does not match the verified manifest")
    plan = PlanOut.model_validate(replay["plan"])
    metrics = {metric.metric_id: metric for metric in manifest.metrics}
    fields = {}
    for field in plan.result.fields:
        if field.type in {"string", "boolean"}:
            value = replay["scalar_fields"][field.field]["value"]
        else:
            value = metrics[field.field].canonical_value
            if value is not None:
                if field.type == "integer":
                    value = int(value)
                elif field.type == "number":
                    value = float(value)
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


def _build_planning_decision_attempt(answer: BoundaryAnswer, *, run_id: str) -> dict:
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
    evidence_body = {
        "run_id": run_id,
        "verification_level": "verified_dsl",
        "values": {},
        "artifact_sha256": None,
        "source_points_sha256": None,
        "table_sha256": None,
    }
    return {"result": result, "evidence": {**evidence_body, "sha256": canonical_digest(evidence_body)}}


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
        attempt = _build_planning_decision_attempt(outcome.answer, run_id=outcome.run_id)
    else:
        attempt = {"result": None, "evidence": None}
    return {
        "task_id": task_id,
        "repeat": repeat,
        "run_id": outcome.run_id,
        "heal_count": outcome.heal_count,
        "elapsed_ms": outcome.elapsed_ms,
        "container_triggered": outcome.container_triggered,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "attempts": [attempt],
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
) -> tuple[Path, dict[str, GraphRunOutcome]]:
    return run_benchmark_suite(
        M3_TASK_IDS, M3FixturePlanner(fault_task_ids=fault_task_ids),
        executor=executor, store=store, image_id=image_id,
        benchmark_dir=benchmark_dir, output_dir=output_dir, inputs_root=inputs_root,
        published_root=published_root, logs_root=logs_root,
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
) -> tuple[Path, dict[str, GraphRunOutcome]]:
    tasks, metadata = _benchmark_inputs(benchmark_dir)
    suite_tasks = {
        task["id"]: task for task in tasks["tasks"]
        if task["id"] in task_ids and task["level"] == task["id"].partition("-")[0]
    }
    outcomes = {}
    runs = []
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
        outcome = run_m1_graph(
            executor=executor, store=store, image_id=image_id, planner=planner,
            session_id=session_id, question=task["question"], dataset_records=records,
            published_root=published_root, logs_root=logs_root, inputs_root=inputs_root,
            started_monotonic=started,
        )
        outcomes[task_id] = outcome
        runs.append(build_run_entry(outcome, task_id=task_id, repeat=1, submission_dir=output_dir))

    output_dir.mkdir(parents=True, exist_ok=True)
    submission_path = output_dir / "submission.json"
    submission = {**metadata, "runs": runs}
    submission_path.write_text(
        json.dumps(submission, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    return submission_path, outcomes
