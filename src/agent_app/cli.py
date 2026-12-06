"""Local MVP command line."""

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import uuid4

from agent_app import config
from agent_app.eval_adapter import (
    L1_TASK_IDS, M2_TASK_IDS, M3_TASK_IDS, run_l1_benchmark, run_m2_benchmark, run_m3_benchmark,
    run_m3_paired_benchmark,
)
from agent_app.eval_route_b import run_route_b_paired_eval
from agent_app.graph.m1_graph import GraphRunOutcome, run_m1_graph
from agent_app.planner.fixtures import L1FixturePlanner, M2FixturePlanner, M3FixturePlanner
from agent_app.sandbox.executor import SandboxExecutor, SandboxInfraError
from agent_app.sandbox.profile_runner import ProfileExecutionError, run_profile_dataset
from agent_app.sandbox.smoke import SMOKE_GATES, docker_client, resolve_trusted_image
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord, IntakeError, ingest_csv, ingest_dataset

DEFAULT_BENCHMARK_DIR = Path(__file__).resolve().parents[2] / "benchmark"
GLOBAL_TIMEOUT_MS = 180_000


def smoke() -> int:
    root = config.RUNTIME_ROOT
    try:
        with closing(docker_client()) as client:
            image = resolve_trusted_image(client)
            print(f"IMAGE {image.id}", flush=True)
            for name in ("inputs", "published"):
                (root / name).mkdir(parents=True, exist_ok=True)
            with SandboxExecutor(client, RunStore(root / "db.sqlite"), root / "staging") as executor:
                executor.startup_cleanup(image_id=image.id)
                failed = False
                for name, gate in SMOKE_GATES.items():
                    if not executor.admission_open:
                        print(f"FAIL {name} | Admission closed by previous failure", file=sys.stderr, flush=True)
                        return 1
                    try:
                        print(f"PASS {name} | {gate(executor, image.id)}", flush=True)
                    except Exception as exc:
                        print(f"FAIL {name} | {exc}", file=sys.stderr, flush=True)
                        failed = True
                return int(failed)
    except Exception as exc:
        print(f"FAIL smoke setup | INFRA_ERROR | {exc}", file=sys.stderr, flush=True)
        return 1


def _intake_dataset(
    source_path: Path,
    store: RunStore,
    inputs_root: Path,
    *,
    session_id: str,
    sheet: str | None,
    parser_profile_id: str | None,
) -> DatasetRecord:
    if Path(source_path).suffix.lower() == ".csv" and sheet is None and parser_profile_id is None:
        return ingest_csv(source_path, store, inputs_root, session_id=session_id)
    return ingest_dataset(
        source_path, store, inputs_root, session_id=session_id,
        sheet=sheet, parser_profile_id=parser_profile_id,
    )


def profile(
    csv_path: Path, session_id: str, *, sheet: str | None = None, parser_profile_id: str | None = None,
) -> int:
    root = config.RUNTIME_ROOT
    store = RunStore(root / "db.sqlite")
    try:
        with closing(docker_client()) as client:
            image = resolve_trusted_image(client)
            with SandboxExecutor(client, store, root / "staging") as executor:
                executor.startup_cleanup(image_id=image.id)
                record = _intake_dataset(
                    csv_path, store, root / "inputs", session_id=session_id,
                    sheet=sheet, parser_profile_id=parser_profile_id,
                )
                result = run_profile_dataset(
                    executor, store, image.id, session_id=session_id,
                    dataset_id=record.dataset_id, dataset_version=record.version,
                )
        print(json.dumps({
            "dataset_id": record.dataset_id,
            "sha256": record.sha256,
            "cache_hit": result.cache_hit,
            "container_triggered": result.container_triggered,
            "profile": result.profile.model_dump(mode="json"),
        }, ensure_ascii=False))
        return 0
    except (IntakeError, ProfileExecutionError) as exc:
        print(f"FAIL profile | {exc.code} | {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"FAIL profile | INFRA_ERROR | {exc}", file=sys.stderr)
    return 1


def run(
    csv_path: Path,
    question: str,
    session_id: str,
    *,
    inject_plan_retry: bool,
    sheet: str | None = None,
    parser_profile_id: str | None = None,
    extra_datasets: Sequence[Path] = (),
    extra_sheet: str | None = None,
    extra_parser_profile_id: str | None = None,
) -> int:
    root = config.RUNTIME_ROOT
    store = RunStore(root / "db.sqlite")
    run_id = None
    try:
        if len(extra_datasets) > 1:
            raise IntakeError("INPUT_INVALID", "A run accepts at most two datasets")
        if not extra_datasets and (extra_sheet is not None or extra_parser_profile_id is not None):
            raise IntakeError("INPUT_INVALID", "Extra dataset options require --extra-dataset")
        if M3FixturePlanner.matches_m3_question(question):
            planner = M3FixturePlanner(fault_task_ids=set(M3_TASK_IDS) if inject_plan_retry else None)
        elif extra_datasets or M2FixturePlanner.matches_l2_question(question):
            planner = M2FixturePlanner(fault_task_ids=set(M2_TASK_IDS) if inject_plan_retry else None)
        else:
            planner = L1FixturePlanner(fault_task_ids=set(L1_TASK_IDS) if inject_plan_retry else None)
        with closing(docker_client()) as client:
            image = resolve_trusted_image(client)
            with SandboxExecutor(client, store, root / "staging") as executor:
                executor.startup_cleanup(image_id=image.id)
                started = monotonic()
                record = _intake_dataset(
                    csv_path, store, root / "inputs", session_id=session_id,
                    sheet=sheet, parser_profile_id=parser_profile_id,
                )
                if (monotonic() - started) * 1000 >= GLOBAL_TIMEOUT_MS:
                    raise IntakeError("BUDGET_EXHAUSTED", "Execution budget exhausted during dataset intake")
                records = [record]
                for path in extra_datasets:
                    records.append(_intake_dataset(
                        path, store, root / "inputs", session_id=session_id,
                        sheet=extra_sheet, parser_profile_id=extra_parser_profile_id,
                    ))
                if (monotonic() - started) * 1000 >= GLOBAL_TIMEOUT_MS:
                    raise IntakeError("BUDGET_EXHAUSTED", "Execution budget exhausted during dataset intake")
                run_id = f"run_{uuid4().hex}"
                outcome = run_m1_graph(
                    executor=executor, store=store, image_id=image.id, planner=planner,
                    session_id=session_id, question=question, dataset_records=records,
                    inputs_root=root / "inputs", published_root=root / "published", logs_root=root / "logs",
                    run_id=run_id, started_monotonic=started,
                )
        result = {
            "run_id": outcome.run_id,
            "status": outcome.status,
            "plan_retry_count": outcome.plan_retry_count,
            "heal_count": outcome.heal_count,
            "dsl_run_count": outcome.dsl_run_count,
            "verification_level": outcome.bundle.published.verification_level if outcome.bundle else None,
            "trace_path": str(outcome.trace_path),
        }
        if outcome.answer is not None:
            result["answer"] = outcome.answer.model_dump(mode="json")
        if outcome.failure is not None:
            result["failure"] = outcome.failure.model_dump(mode="json")
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except Exception as exc:
        if isinstance(exc, (IntakeError, SandboxInfraError)):
            code, hint = exc.code, str(exc)
        else:
            code, hint = "INFRA_ERROR", "Run setup failed"
        print(json.dumps({
            "run_id": run_id,
            "status": "failed",
            "plan_retry_count": 0,
            "heal_count": 0,
            "dsl_run_count": 0,
            "verification_level": None,
            "trace_path": None,
            "failure": {"code": code, "hint": hint, "digest": sha256(f"{code}:{hint}".encode("utf-8")).hexdigest()},
        }, ensure_ascii=False, allow_nan=False))
        return 1

    return int(outcome.status != "completed")


def eval_l1(output_dir: Path, benchmark_dir: Path, *, inject_plan_retry: str | None) -> int:
    return _eval_benchmark(
        output_dir, benchmark_dir, inject_plan_retry=inject_plan_retry,
        command="eval-l1", run_benchmark=run_l1_benchmark, expected_task_ids=L1_TASK_IDS,
    )


def eval_m2(output_dir: Path, benchmark_dir: Path, *, inject_plan_retry: str | None) -> int:
    return _eval_benchmark(
        output_dir, benchmark_dir, inject_plan_retry=inject_plan_retry,
        command="eval-m2", run_benchmark=run_m2_benchmark, expected_task_ids=M2_TASK_IDS,
    )


def eval_m3(output_dir: Path, benchmark_dir: Path, *, inject_plan_retry: str | None) -> int:
    return _eval_benchmark(
        output_dir, benchmark_dir, inject_plan_retry=inject_plan_retry,
        command="eval-m3", run_benchmark=run_m3_benchmark, expected_task_ids=M3_TASK_IDS,
    )


def _no_hallucinations(variant: dict) -> bool:
    numeric = variant["numeric_hallucination"]
    return numeric["tasks"]["bad"] == 0 and numeric["claims"]["bad"] == 0


def _complete_paired_runs(
    report: dict, variant_names: set[str], id_field: str, case_ids: Sequence[str], *, minimum_repeats: int = 1,
) -> bool:
    variants = report.get("variants", {})
    denominator = report.get("denominator", {})
    repeats = denominator.get("repeats")
    if (
        report.get("status") != "complete" or set(variants) != variant_names
        or type(repeats) is not int or repeats < minimum_repeats
    ):
        return False
    n = len(case_ids) * repeats
    if denominator.get("n") != n or any(len(variant["runs"]) != n for variant in variants.values()):
        return False
    expected = {(case_id, repeat) for case_id in case_ids for repeat in range(1, repeats + 1)}
    return all(
        {(run[id_field], run["repeat"]) for run in variant["runs"] if type(run["repeat"]) is int} == expected
        for variant in variants.values()
    )


def _m3_paired_gate(report: dict) -> bool:
    if not _complete_paired_runs(
        report, {"plan_retry_off", "plan_retry_on"}, "task_id", M3_TASK_IDS, minimum_repeats=3,
    ):
        return False
    off, on = (report["variants"][name] for name in ("plan_retry_off", "plan_retry_on"))
    faults = set(report["manifest"]["fault_task_ids"])
    n = report["denominator"]["n"]
    return (
        bool(faults)
        and on["pass_at_1"]["passed"] == n
        and off["pass_at_1"]["passed"] == n - len(faults) * report["denominator"]["repeats"]
        and {run["task_id"] for run in off["runs"] if run["first_pass_attempt"] is None} == faults
        and all(
            run.get("reason_code") in {"SCHEMA_INVALID", "COLUMN_MISMATCH", "TYPE_ERROR", "POLICY_DENIED"}
            for run in off["runs"] if run["first_pass_attempt"] is None
        )
        and all(run.get("plan_retry_count") == 0 for run in off["runs"])
        and all(
            run.get("plan_retry_count", 0) >= 1 if run["task_id"] in faults else run.get("plan_retry_count", 0) == 0
            for run in on["runs"]
        )
        and all(
            variant.get("formal_latency") is True and variant["n"] == n
            and variant["heal_count_is_zero"] and not variant["verification_levels"]["sandbox_audited"]
            and _no_hallucinations(variant) for variant in (off, on)
        )
    )


def _route_b_paired_gate(report: dict) -> bool:
    expected = {
        "self_heal_off": {"RB-01": (1, 0, None), "RB-02": (None, 0, "SYNTAX_ERROR"),
                          "RB-03": (None, 0, "COLUMN_MISMATCH"), "RB-04": (None, 0, "COLUMN_MISMATCH"),
                          "RB-05": (None, 0, "COLUMN_MISMATCH"), "RB-06": (None, 0, "RESOURCE_LIMIT")},
        "self_heal_on": {"RB-01": (1, 0, None), "RB-02": (2, 1, None), "RB-03": (2, 1, None),
                         "RB-04": (3, 2, None), "RB-05": (None, 1, "COLUMN_MISMATCH"),
                         "RB-06": (None, 0, "RESOURCE_LIMIT")},
    }
    if not _complete_paired_runs(report, set(expected), "scenario_id", tuple(expected["self_heal_off"])):
        return False
    return all(
        _no_hallucinations(variant)
        and all(
            (run["first_pass_attempt"], run["heal_count"], run["reason_code"]) == expected[name][run["scenario_id"]]
            and (run["verification_level"] == "sandbox_audited" if run["first_pass_attempt"] else not run["artifacts"])
            for run in variant["runs"]
        )
        for name, variant in report["variants"].items()
    )


def _eval_paired(
    output_dir: Path,
    *,
    command: str,
    run_evaluation: Callable[..., tuple[Path, dict]],
    gate: Callable[[dict], bool],
    **options,
) -> int:
    root = config.RUNTIME_ROOT
    store = RunStore(root / "db.sqlite")
    try:
        with closing(docker_client()) as client:
            image = resolve_trusted_image(client)
            with SandboxExecutor(client, store, root / "staging") as executor:
                executor.startup_cleanup(image_id=image.id)
                report_path, report = run_evaluation(
                    executor=executor, store=store, image_id=image.id, output_dir=output_dir,
                    inputs_root=root / "inputs", published_root=root / "published", logs_root=root / "logs",
                    **options,
                )
        passed = gate(report)
        print(json.dumps({
            "passed": passed, "report_path": str(report_path), "denominator": report["denominator"],
            "paired_deltas": report["paired_deltas"],
        }, ensure_ascii=False, allow_nan=False))
        return int(not passed)
    except Exception as exc:
        print(f"FAIL {command} | {exc}", file=sys.stderr)
        return 1


def _eval_benchmark(
    output_dir: Path,
    benchmark_dir: Path,
    *,
    inject_plan_retry: str | None,
    command: str,
    run_benchmark: Callable[..., tuple[Path, dict[str, GraphRunOutcome]]],
    expected_task_ids: Sequence[str],
) -> int:
    root = config.RUNTIME_ROOT
    store = RunStore(root / "db.sqlite")
    report_path = output_dir / "report.json"
    try:
        with closing(docker_client()) as client:
            image = resolve_trusted_image(client)
            with SandboxExecutor(client, store, root / "staging") as executor:
                executor.startup_cleanup(image_id=image.id)
                submission_path, outcomes = run_benchmark(
                    executor=executor, store=store, image_id=image.id, benchmark_dir=benchmark_dir,
                    output_dir=output_dir, inputs_root=root / "inputs", published_root=root / "published",
                    logs_root=root / "logs", fault_task_ids={inject_plan_retry} if inject_plan_retry else None,
                )
                subprocess.run(
                    [sys.executable, str(benchmark_dir / "evaluate.py"), str(submission_path), "--output", str(report_path)],
                    check=True,
                )
                report = json.loads(report_path.read_text(encoding="utf-8"))
        summary, runs = report["summary"], report["runs"]
        numeric = summary["numeric_hallucination"]
        passed, total = summary["pass_at_1"]["passed"], summary["n"]
        claims = numeric["claims"]
        print(json.dumps({
            "passed": passed,
            "total": total,
            "pass_at_1": summary["pass_at_1"]["rate"],
            "task_hallucination_rate": numeric["tasks"]["rate"],
            "claim_hallucination_rate": claims["rate"],
            "submission_path": str(submission_path),
            "report_path": str(report_path),
            "tasks": {
                task_id: {
                    "plan_retry_count": outcome.plan_retry_count,
                    "heal_count": outcome.heal_count,
                    "dsl_run_count": outcome.dsl_run_count,
                }
                for task_id, outcome in outcomes.items()
            },
        }, ensure_ascii=False, allow_nan=False))
        return int(not (
            len(runs) == total == len(expected_task_ids)
            and {run["task_id"] for run in runs} == set(expected_task_ids)
            and all(run.get("repeat") == 1 for run in runs)
            and passed == total and numeric["tasks"]["bad"] == 0
            and (claims["bad"] == 0 or (claims["total"] == 0 and claims["bad"] is None))
        ))
    except Exception as exc:
        print(f"FAIL {command} | {exc}", file=sys.stderr)
        return 1


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="agent_app")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke")
    serve_parser = commands.add_parser("serve")
    serve_parser.add_argument("--host", choices=("127.0.0.1", "localhost", "::1"), default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--enable-extended-mcp",
        action="store_true",
        help="Also mount the extended 7-tool Agent MCP server at /mcp/agent (default /mcp keeps RFC 3 tools).",
    )
    profile_parser = commands.add_parser("profile")
    run_parser = commands.add_parser("run")
    for dataset_parser in (profile_parser, run_parser):
        dataset_parser.add_argument("csv_path", type=Path, metavar="dataset_path")
        dataset_parser.add_argument("--session-id", default="local")
        dataset_parser.add_argument("--sheet")
        dataset_parser.add_argument("--parser-profile")
    run_parser.add_argument("--question", required=True)
    run_parser.add_argument("--inject-plan-retry", action="store_true")
    run_parser.add_argument("--extra-dataset", type=Path, action="append", default=[])
    run_parser.add_argument("--extra-sheet")
    run_parser.add_argument("--extra-parser-profile")
    for command, task_ids in (("eval-l1", L1_TASK_IDS), ("eval-m2", M2_TASK_IDS), ("eval-m3", M3_TASK_IDS)):
        eval_parser = commands.add_parser(command)
        eval_parser.add_argument("--output-dir", type=Path, default=config.RUNTIME_ROOT / command)
        eval_parser.add_argument("--inject-plan-retry", choices=task_ids)
        eval_parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    for command, repeats in (("eval-m3-paired", 3), ("eval-route-b", 1)):
        paired_parser = commands.add_parser(command)
        paired_parser.add_argument("--output-dir", type=Path, default=config.RUNTIME_ROOT / command)
        paired_parser.add_argument("--repeats", type=int, default=repeats)
        if command == "eval-m3-paired":
            paired_parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
            paired_parser.add_argument("--inject-plan-retry", action="append", choices=M3_TASK_IDS)
    args = parser.parse_args()
    if args.command == "smoke":
        return smoke()
    if args.command == "serve":
        import uvicorn

        from agent_app.api.app import create_app

        uvicorn.run(
            create_app(enable_extended_mcp=args.enable_extended_mcp),
            host=args.host,
            port=args.port,
        )
        return 0
    if args.command == "profile":
        return profile(args.csv_path, args.session_id, sheet=args.sheet, parser_profile_id=args.parser_profile)
    if args.command == "run":
        return run(
            args.csv_path, args.question, args.session_id, inject_plan_retry=args.inject_plan_retry,
            sheet=args.sheet, parser_profile_id=args.parser_profile, extra_datasets=args.extra_dataset,
            extra_sheet=args.extra_sheet, extra_parser_profile_id=args.extra_parser_profile,
        )
    if args.command == "eval-m3":
        return eval_m3(args.output_dir, args.benchmark_dir, inject_plan_retry=args.inject_plan_retry)
    if args.command in {"eval-m3-paired", "eval-route-b"} and args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.command == "eval-m3-paired":
        return _eval_paired(
            args.output_dir, command=args.command, run_evaluation=run_m3_paired_benchmark, gate=_m3_paired_gate,
            benchmark_dir=args.benchmark_dir, repeats=args.repeats,
            fault_task_ids=set(args.inject_plan_retry) if args.inject_plan_retry is not None else None,
        )
    if args.command == "eval-route-b":
        return _eval_paired(
            args.output_dir, command=args.command, run_evaluation=run_route_b_paired_eval,
            gate=_route_b_paired_gate, repeats=args.repeats,
        )
    if args.command == "eval-m2":
        return eval_m2(args.output_dir, args.benchmark_dir, inject_plan_retry=args.inject_plan_retry)
    return eval_l1(args.output_dir, args.benchmark_dir, inject_plan_retry=args.inject_plan_retry)


if __name__ == "__main__":
    raise SystemExit(main())
