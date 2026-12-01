import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from agent_app import cli
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox.profile_runner import ProfileRunResult
from agent_app.schemas import ProfileOut
from agent_app.storage.db import RunStore


def test_profile_cli_writes_emoji_header_as_utf8(tmp_path, monkeypatch):
    label = "sales \U0001f4c8"
    source = tmp_path / "sales.csv"
    source.write_text(f"{label}\n42\n", encoding="utf-8")
    profile = ProfileOut.model_validate(
        profile_csv_path(source, dataset_id="sales", profile_id="prof_cli"),
    )
    RunStore(tmp_path / "db.sqlite").init_db()
    monkeypatch.setattr(cli.config, "RUNTIME_ROOT", tmp_path)
    monkeypatch.setattr(cli, "docker_client", Mock())
    monkeypatch.setattr(cli, "resolve_trusted_image", Mock())
    monkeypatch.setattr(cli, "SandboxExecutor", MagicMock())
    monkeypatch.setattr(cli, "run_profile_dataset", Mock(return_value=ProfileRunResult(
        profile=profile, cache_hit=False, run_id="run", container_triggered=True, elapsed_ms=0,
    )))
    monkeypatch.setattr(sys, "argv", ["agent_app", "profile", str(source)])

    with (
        io.TextIOWrapper(io.BytesIO(), encoding="gbk") as stdout,
        io.TextIOWrapper(io.BytesIO(), encoding="gbk") as stderr,
        monkeypatch.context() as streams,
    ):
        streams.setattr(sys, "stdout", stdout)
        streams.setattr(sys, "stderr", stderr)
        assert cli.main() == 0
        stdout.flush()
        output = stdout.buffer.getvalue()

    assert label.encode("utf-8") in output
    assert json.loads(output.decode("utf-8"))["profile"]["columns"][0]["label"] == label


@pytest.fixture
def sandbox_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.config, "RUNTIME_ROOT", tmp_path)
    monkeypatch.setattr(cli, "docker_client", Mock())
    monkeypatch.setattr(cli, "resolve_trusted_image", Mock(return_value=SimpleNamespace(id="sha256:trusted")))
    factory = MagicMock()
    monkeypatch.setattr(cli, "SandboxExecutor", factory)
    return factory.return_value.__enter__.return_value


@pytest.mark.parametrize("status, exit_code", [("completed", 0), ("failed", 1)])
def test_run_cli_parses_flags_and_prints_utf8(status, exit_code, tmp_path, monkeypatch, sandbox_cli):
    source = tmp_path / "明细.csv"
    question = "华东订单有多少行？"
    session = "session-a"
    trace_path = tmp_path / "logs" / "trace_cli.jsonl"
    record = object()
    succeeded = status == "completed"
    payload_key = "answer" if succeeded else "failure"
    message = {"text": "华东订单 📈"}
    payload = Mock()
    payload.model_dump.return_value = message
    outcome = SimpleNamespace(
        status=status, run_id="run_cli", plan_retry_count=1, heal_count=0, dsl_run_count=int(succeeded),
        trace_path=trace_path,
        bundle=SimpleNamespace(published=SimpleNamespace(verification_level="verified_dsl")) if succeeded else None,
        answer=payload if succeeded else None, failure=None if succeeded else payload,
    )
    ingest = Mock(return_value=record)
    planner = Mock()
    graph = Mock(return_value=outcome)
    monkeypatch.setattr(cli, "ingest_csv", ingest)
    monkeypatch.setattr(cli, "monotonic", lambda: 123.0)
    monkeypatch.setattr(cli, "run_m1_graph", graph)
    monkeypatch.setattr(cli, "L1FixturePlanner", planner)
    monkeypatch.setattr(sys, "argv", [
        "agent_app", "run", str(source), "--question", question, "--session-id", session, "--inject-plan-retry",
    ])

    with io.TextIOWrapper(io.BytesIO(), encoding="gbk") as stdout, monkeypatch.context() as streams:
        streams.setattr(sys, "stdout", stdout)
        assert cli.main() == exit_code
        stdout.flush()
        output = stdout.buffer.getvalue()

    assert message["text"].encode("utf-8") in output
    assert json.loads(output) == {
        "status": status, "run_id": "run_cli", "plan_retry_count": 1, "heal_count": 0,
        "dsl_run_count": int(succeeded), "trace_path": str(trace_path),
        "verification_level": "verified_dsl" if succeeded else None, payload_key: message,
    }
    sandbox_cli.startup_cleanup.assert_called_once_with(image_id="sha256:trusted")
    ingest.assert_called_once_with(source, graph.call_args.kwargs["store"], tmp_path / "inputs", session_id=session)
    planner.assert_called_once_with(fault_task_ids=set(cli.L1_TASK_IDS))
    graph.assert_called_once_with(
        executor=sandbox_cli, store=graph.call_args.kwargs["store"], image_id="sha256:trusted",
        planner=planner.return_value, session_id=session, question=question, dataset_records=[record],
        inputs_root=tmp_path / "inputs", published_root=tmp_path / "published", logs_root=tmp_path / "logs",
        run_id=graph.call_args.kwargs["run_id"], started_monotonic=123.0,
    )


def test_run_cli_preserves_assigned_run_id_on_exception(tmp_path, monkeypatch, sandbox_cli, capsys):
    monkeypatch.setattr(cli, "ingest_csv", Mock())
    graph = Mock(side_effect=RuntimeError("unexpected graph error"))
    monkeypatch.setattr(cli, "run_m1_graph", graph)

    assert cli.run(tmp_path / "source.csv", "question", "local", inject_plan_retry=False) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["run_id"] == graph.call_args.kwargs["run_id"]
    assert result["run_id"].startswith("run_")
    assert result["failure"]["code"] == "INFRA_ERROR"


@pytest.mark.parametrize(
    "passed, total, task_bad, claim_bad, claim_total, exit_code",
    [
        (6, 6, 0, 0, 4, 0),
        (0, 6, 0, 0, 4, 1),
        (6, 6, 1, 0, 4, 1),
        (6, 6, 0, 1, 4, 1),
        (6, 6, 0, None, 0, 0),
        (6, 6, 0, None, 4, 1),
        (0, 0, 0, 0, 0, 1),
    ],
)
def test_eval_l1_cli_invokes_grader_and_prints_utf8(
    tmp_path, monkeypatch, sandbox_cli, passed, total, task_bad, claim_bad, claim_total, exit_code,
):
    output_dir = tmp_path / "评测 📈"
    output_dir.mkdir()
    benchmark_dir = tmp_path / "benchmark"
    submission_path = output_dir / "submission.json"
    report_path = output_dir / "report.json"
    outcomes = {
        task_id: SimpleNamespace(plan_retry_count=int(task_id == "L1-01"), heal_count=0, dsl_run_count=1)
        for task_id in cli.L1_TASK_IDS
    }
    benchmark = Mock(return_value=(submission_path, outcomes))
    sandbox_context = cli.SandboxExecutor.return_value
    pass_rate = passed / total if total else None
    task_rate = task_bad / total if total else None
    claim_rate = claim_bad / claim_total if claim_total and claim_bad is not None else None

    def grade(args, *, check):
        assert args == [
            sys.executable, str(benchmark_dir / "evaluate.py"), str(submission_path), "--output", str(report_path),
        ]
        assert check is True
        sandbox_context.__exit__.assert_not_called()
        report_path.write_text(json.dumps({"runs": [
            {"task_id": task_id, "repeat": 1} for task_id in cli.L1_TASK_IDS[:total]
        ], "summary": {
            "n": total,
            "pass_at_1": {"passed": passed, "rate": pass_rate},
            "numeric_hallucination": {
                "tasks": {"bad": task_bad, "total": total, "rate": task_rate},
                "claims": {"bad": claim_bad, "total": claim_total, "rate": claim_rate},
            },
        }}), encoding="utf-8")

    grader = Mock(side_effect=grade)
    monkeypatch.setattr(cli, "run_l1_benchmark", benchmark)
    monkeypatch.setattr(cli.subprocess, "run", grader)
    monkeypatch.setattr(sys, "argv", [
        "agent_app", "eval-l1", "--output-dir", str(output_dir), "--benchmark-dir", str(benchmark_dir),
        "--inject-plan-retry", "L1-01",
    ])

    with io.TextIOWrapper(io.BytesIO(), encoding="gbk") as stdout, monkeypatch.context() as streams:
        streams.setattr(sys, "stdout", stdout)
        assert cli.main() == exit_code
        stdout.flush()
        output = stdout.buffer.getvalue()

    assert output_dir.name.encode("utf-8") in output
    assert json.loads(output) == {
        "passed": passed, "total": total, "pass_at_1": pass_rate,
        "task_hallucination_rate": task_rate, "claim_hallucination_rate": claim_rate,
        "submission_path": str(submission_path), "report_path": str(report_path),
        "tasks": {task_id: vars(outcome) for task_id, outcome in outcomes.items()},
    }
    sandbox_cli.startup_cleanup.assert_called_once_with(image_id="sha256:trusted")
    benchmark.assert_called_once_with(
        executor=sandbox_cli, store=benchmark.call_args.kwargs["store"], image_id="sha256:trusted",
        benchmark_dir=benchmark_dir, output_dir=output_dir, inputs_root=tmp_path / "inputs",
        published_root=tmp_path / "published", logs_root=tmp_path / "logs", fault_task_ids={"L1-01"},
    )
    grader.assert_called_once()


def test_eval_l1_default_benchmark_dir_is_repo_anchored(tmp_path, monkeypatch):
    expected = Path(__file__).resolve().parents[2] / "benchmark"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["agent_app", "eval-l1"])
    evaluate = Mock(return_value=0)
    monkeypatch.setattr(cli, "eval_l1", evaluate)

    assert cli.main() == 0
    assert evaluate.call_args.args[1] == expected


@pytest.mark.parametrize(("command", "task_ids"), [
    ("l1", cli.L1_TASK_IDS), ("m2", cli.M2_TASK_IDS), ("m3", cli.M3_TASK_IDS),
])
@pytest.mark.parametrize("defect", [None, "partial", "missing_run", "duplicate", "wrong_task", "wrong_repeat"])
def test_eval_cli_requires_exact_task_coverage(command, task_ids, defect, tmp_path, monkeypatch, sandbox_cli):
    report_path = tmp_path / "report.json"
    runs = [{"task_id": task_id, "repeat": 1} for task_id in task_ids]
    total = len(runs)
    if defect == "partial":
        runs = runs[:1]
        total = len(runs)
    elif defect == "missing_run":
        runs.pop()
    elif defect == "duplicate":
        runs[-1] = runs[0].copy()
    elif defect == "wrong_task":
        runs[-1]["task_id"] = "unrelated"
    elif defect == "wrong_repeat":
        runs[-1]["repeat"] = 2
    report_path.write_text(json.dumps({
        "runs": runs,
        "summary": {
            "n": total,
            "pass_at_1": {"passed": total, "rate": 1},
            "numeric_hallucination": {
                "tasks": {"bad": 0, "rate": 0},
                "claims": {"bad": 0, "rate": 0},
            },
        },
    }), encoding="utf-8")
    monkeypatch.setattr(cli, f"run_{command}_benchmark", Mock(return_value=(tmp_path / "submission.json", {})))
    monkeypatch.setattr(cli.subprocess, "run", Mock())
    monkeypatch.setattr(sys, "argv", ["agent_app", f"eval-{command}", "--output-dir", str(tmp_path)])

    assert cli.main() == (0 if defect is None else 1)


@pytest.mark.parametrize(
    "command, flags, repeats, evaluator, default_faults",
    [
        ("eval-m3-paired", [], 3, cli.run_m3_paired_benchmark, None),
        ("eval-m3-paired", ["--inject-plan-retry", "L3-06", "--inject-plan-retry", "L4-04",
                            "--repeats", "2"], 2, cli.run_m3_paired_benchmark, {"L3-06", "L4-04"}),
        ("eval-route-b", [], 1, cli.run_route_b_paired_eval, None),
    ],
)
def test_paired_eval_cli_parses_variant_options(command, flags, repeats, evaluator, default_faults, tmp_path, monkeypatch):
    run_evaluation = Mock(return_value=0)
    monkeypatch.setattr(cli, "_eval_paired", run_evaluation)
    monkeypatch.setattr(sys, "argv", ["agent_app", command, "--output-dir", str(tmp_path), *flags])

    assert cli.main() == 0
    assert run_evaluation.call_args.args == (tmp_path,)
    options = run_evaluation.call_args.kwargs
    assert options["command"] == command
    assert options["repeats"] == repeats
    assert options["run_evaluation"] is evaluator
    if command == "eval-m3-paired":
        assert options["fault_task_ids"] == default_faults
        assert options["benchmark_dir"] == cli.DEFAULT_BENCHMARK_DIR


def _complete_route_b_report():
    failures = (None, "SYNTAX_ERROR", "COLUMN_MISMATCH", "COLUMN_MISMATCH", "COLUMN_MISMATCH", "RESOURCE_LIMIT")
    variants = {}
    for name, slots, heals in (
        ("self_heal_off", (1, None, None, None, None, None), (0, 0, 0, 0, 0, 0)),
        ("self_heal_on", (1, 2, 2, 3, None, None), (0, 1, 1, 2, 1, 0)),
    ):
        variants[name] = {
            "numeric_hallucination": {"tasks": {"bad": 0}, "claims": {"bad": 0}},
            "runs": [
                {"scenario_id": f"RB-{index:02d}", "repeat": 1, "first_pass_attempt": slot, "heal_count": heal,
                 "reason_code": None if slot else failure, "verification_level": "sandbox_audited" if slot else None,
                 "artifacts": []}
                for index, (slot, heal, failure) in enumerate(zip(slots, heals, failures, strict=True), start=1)
            ],
        }
    return {"status": "complete", "denominator": {"n": 6, "repeats": 1}, "variants": variants, "paired_deltas": {}}


def _complete_m3_report(repeats, faults=("L3-06",)):
    n = len(cli.M3_TASK_IDS) * repeats
    variants = {}
    for name in ("plan_retry_off", "plan_retry_on"):
        retry_enabled = name == "plan_retry_on"
        variants[name] = {
            "n": n, "pass_at_1": {"passed": n if retry_enabled else n - len(faults) * repeats},
            "heal_count_is_zero": True, "formal_latency": repeats >= 3,
            "verification_levels": {"sandbox_audited": 0},
            "numeric_hallucination": {"tasks": {"bad": 0}, "claims": {"bad": 0}},
            "runs": [
                {"task_id": task_id, "repeat": repeat,
                 "first_pass_attempt": 1 if retry_enabled or task_id not in faults else None,
                 "reason_code": "SCHEMA_INVALID" if not retry_enabled and task_id in faults else None,
                 "plan_retry_count": int(retry_enabled and task_id in faults)}
                for task_id in cli.M3_TASK_IDS for repeat in range(1, repeats + 1)
            ],
        }
    return {
        "status": "complete", "manifest": {"fault_task_ids": list(faults)}, "denominator": {"n": n, "repeats": repeats},
        "variants": variants, "paired_deltas": {},
    }


@pytest.mark.parametrize("defect", [None, "incomplete", "missing_variant", "duplicate_case", "missing_repeat"])
def test_route_b_gate_requires_both_variants_and_exact_pairs(defect, tmp_path, monkeypatch, sandbox_cli):
    report = _complete_route_b_report()
    if defect == "incomplete":
        report["status"] = "incomplete"
    elif defect == "missing_variant":
        del report["variants"]["self_heal_off"]
    elif defect == "duplicate_case":
        runs = report["variants"]["self_heal_on"]["runs"]
        runs[-1] = runs[0].copy()
    elif defect == "missing_repeat":
        report["variants"]["self_heal_on"]["runs"][0]["repeat"] = 2
    monkeypatch.setattr(cli, "run_route_b_paired_eval", lambda **_: (tmp_path / "report.json", report))
    monkeypatch.setattr(sys, "argv", ["agent_app", "eval-route-b", "--output-dir", str(tmp_path)])

    assert cli.main() == (0 if defect is None else 1)


@pytest.mark.parametrize("defect", [None, "under_three_rounds", "nonformal", "incomplete", "missing_variant", "duplicate_case"])
def test_m3_paired_gate_requires_complete_formal_rounds(defect, tmp_path, monkeypatch, sandbox_cli):
    repeats = 2 if defect == "under_three_rounds" else 3
    report = _complete_m3_report(repeats)
    if defect == "nonformal":
        report["variants"]["plan_retry_on"]["formal_latency"] = False
    elif defect == "incomplete":
        report["status"] = "incomplete"
    elif defect == "missing_variant":
        del report["variants"]["plan_retry_off"]
    elif defect == "duplicate_case":
        runs = report["variants"]["plan_retry_on"]["runs"]
        runs[-1] = runs[-2].copy()
    monkeypatch.setattr(cli, "run_m3_paired_benchmark", lambda **_: (tmp_path / "report.json", report))
    monkeypatch.setattr(sys, "argv", ["agent_app", "eval-m3-paired", "--output-dir", str(tmp_path), "--repeats", str(repeats)])

    assert cli.main() == (0 if defect is None else 1)


@pytest.mark.parametrize("defect", ["no_faults", "never_retried", "retried_when_off", "retried_without_fault"])
def test_m3_paired_gate_requires_retries_only_for_injected_faults(defect):
    report = _complete_m3_report(3, faults=() if defect == "no_faults" else ("L3-06",))
    off, on = (report["variants"][name] for name in ("plan_retry_off", "plan_retry_on"))
    if defect == "never_retried":
        for run in on["runs"]:
            run["plan_retry_count"] = 0
    elif defect == "retried_when_off":
        off["runs"][0]["plan_retry_count"] = 1
    elif defect == "retried_without_fault":
        on["runs"][0]["plan_retry_count"] = 1

    assert not cli._m3_paired_gate(report)


@pytest.mark.parametrize(("reason_code", "accepted"), [
    ("SCHEMA_INVALID", True), ("COLUMN_MISMATCH", True), ("TYPE_ERROR", True), ("POLICY_DENIED", True),
    ("INFRA_ERROR", False), ("TIMEOUT", False), ("PROVIDER_ERROR", False), ("BUDGET_EXHAUSTED", False),
    ("CANCELLED", False), (None, False),
])
def test_m3_paired_gate_requires_plan_validation_failure_for_each_fault(reason_code, accepted):
    report = _complete_m3_report(3)
    failed = [run for run in report["variants"]["plan_retry_off"]["runs"] if run["first_pass_attempt"] is None]
    failed[-1]["reason_code"] = reason_code

    assert cli._m3_paired_gate(report) is accepted


@pytest.mark.parametrize("extras", [(), ("corp_financials.csv",)])
def test_run_cli_selects_m2_planner_and_ingests_each_dataset(
    extras, tmp_path, monkeypatch, sandbox_cli, capsys,
):
    paths = [tmp_path / "nav_daily.csv", *(tmp_path / name for name in extras)]
    records = [object() for path in paths]
    ingest = Mock(side_effect=records)
    graph = Mock(return_value=SimpleNamespace(
        status="completed", run_id="run_cli", plan_retry_count=0, heal_count=0, dsl_run_count=1,
        trace_path=tmp_path / "trace.jsonl", bundle=None, answer=None, failure=None,
    ))
    monkeypatch.setattr(cli, "ingest_csv", ingest)
    monkeypatch.setattr(cli, "run_m1_graph", graph)
    monkeypatch.setattr(cli, "monotonic", lambda: 123.0)
    monkeypatch.setattr(sys, "argv", [
        "agent_app", "run", str(paths[0]), "--question", "L2-06" if extras else "L2-04",
        *(flag for path in paths[1:] for flag in ("--extra-dataset", str(path))),
    ])

    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    graph.assert_called_once()
    args = graph.call_args.kwargs
    assert args["dataset_records"] == records
    assert isinstance(args["planner"], cli.M2FixturePlanner)
    assert args["started_monotonic"] == 123.0
    assert ingest.call_args_list == [
        call(path, args["store"], tmp_path / "inputs", session_id="local") for path in paths
    ]


def test_run_cli_rejects_more_than_two_datasets(monkeypatch, sandbox_cli, capsys):
    monkeypatch.setattr(sys, "argv", [
        "agent_app", "run", "nav_daily.csv", "--question", "L2-06",
        "--extra-dataset", "corp_financials.csv", "--extra-dataset", "retail_orders.csv",
    ])

    assert cli.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed"
    assert result["failure"]["code"] == "INPUT_INVALID"
    cli.docker_client.assert_not_called()


def test_run_cli_passes_extra_dataset_options(tmp_path, monkeypatch, sandbox_cli):
    source = tmp_path / "nav_daily.csv"
    extra = tmp_path / "corp_financials.xlsx"
    intake = Mock()
    graph = Mock(return_value=SimpleNamespace(
        status="completed", run_id="run_cli", plan_retry_count=0, heal_count=0, dsl_run_count=1,
        trace_path=tmp_path / "trace.jsonl", bundle=None, answer=None, failure=None,
    ))
    monkeypatch.setattr(cli, "_intake_dataset", intake)
    monkeypatch.setattr(cli, "run_m1_graph", graph)
    monkeypatch.setattr(sys, "argv", [
        "agent_app", "run", str(source), "--question", "L2-06", "--extra-dataset", str(extra),
        "--extra-sheet", "Financials", "--extra-parser-profile", "xlsx_ooxml_v1",
    ])

    assert cli.main() == 0
    store = graph.call_args.kwargs["store"]
    assert intake.call_args_list == [
        call(source, store, tmp_path / "inputs", session_id="local", sheet=None, parser_profile_id=None),
        call(extra, store, tmp_path / "inputs", session_id="local",
             sheet="Financials", parser_profile_id="xlsx_ooxml_v1"),
    ]


@pytest.mark.parametrize("flag", ["--extra-sheet", "--extra-parser-profile"])
def test_run_cli_rejects_extra_options_without_dataset(flag, monkeypatch, sandbox_cli, capsys):
    monkeypatch.setattr(sys, "argv", [
        "agent_app", "run", "nav_daily.csv", "--question", "L2-06", flag, "option",
    ])

    assert cli.main() == 1
    failure = json.loads(capsys.readouterr().out)["failure"]
    assert (failure["code"], failure["hint"]) == (
        "INPUT_INVALID", "Extra dataset options require --extra-dataset",
    )
    cli.docker_client.assert_not_called()


@pytest.mark.parametrize("expire_after", [1, 2])
def test_run_cli_stops_when_intake_exhausts_budget(expire_after, monkeypatch, sandbox_cli, capsys):
    paths = [Path("nav_daily.csv"), Path("corp_financials.csv")]
    intake = Mock()
    graph = Mock()
    monkeypatch.setattr(cli, "_intake_dataset", intake)
    monkeypatch.setattr(cli, "run_m1_graph", graph)
    monkeypatch.setattr(cli, "monotonic", Mock(side_effect=[0.0] * expire_after + [180.0]))
    monkeypatch.setattr(sys, "argv", [
        "agent_app", "run", str(paths[0]), "--question", "L2-06", "--extra-dataset", str(paths[1]),
    ])

    assert cli.main() == 1
    assert json.loads(capsys.readouterr().out)["failure"]["code"] == "BUDGET_EXHAUSTED"
    assert [entry.args[0] for entry in intake.call_args_list] == paths[:expire_after]
    graph.assert_not_called()


@pytest.mark.parametrize(
    "passed, total, task_bad, claim_bad, exit_code",
    [(12, 12, 0, 0, 0), (11, 12, 0, 0, 1), (0, 12, 0, 0, 1),
     (6, 6, 0, 0, 1), (12, 12, 1, 0, 1), (12, 12, 0, 1, 1)],
)
def test_eval_m2_cli_requires_all_twelve_and_zero_hallucinations(
    passed, total, task_bad, claim_bad, exit_code, tmp_path, monkeypatch, sandbox_cli, capsys,
):
    output_dir = tmp_path / "eval-m2"
    output_dir.mkdir()
    submission_path = output_dir / "submission.json"
    report_path = output_dir / "report.json"
    outcomes = {
        task_id: SimpleNamespace(plan_retry_count=int(task_id == "L2-06"), heal_count=0, dsl_run_count=1)
        for task_id in cli.M2_TASK_IDS
    }
    benchmark = Mock(return_value=(submission_path, outcomes))

    def grade(args, *, check):
        assert args == [
            sys.executable, str(cli.DEFAULT_BENCHMARK_DIR / "evaluate.py"),
            str(submission_path), "--output", str(report_path),
        ]
        assert check is True
        cli.SandboxExecutor.return_value.__exit__.assert_not_called()
        report_path.write_text(json.dumps({"runs": [
            {"task_id": task_id, "repeat": 1} for task_id in cli.M2_TASK_IDS[:total]
        ], "summary": {
            "n": total,
            "pass_at_1": {"passed": passed, "rate": passed / total},
            "numeric_hallucination": {
                "tasks": {"bad": task_bad, "total": total, "rate": task_bad / total},
                "claims": {"bad": claim_bad, "total": 24, "rate": claim_bad / 24},
            },
        }}), encoding="utf-8")

    grader = Mock(side_effect=grade)
    monkeypatch.setattr(cli, "run_m2_benchmark", benchmark)
    monkeypatch.setattr(cli.subprocess, "run", grader)
    monkeypatch.setattr(sys, "argv", ["agent_app", "eval-m2", "--inject-plan-retry", "L2-06"])

    assert cli.main() == exit_code
    assert json.loads(capsys.readouterr().out) == {
        "passed": passed, "total": total, "pass_at_1": passed / total,
        "task_hallucination_rate": task_bad / total, "claim_hallucination_rate": claim_bad / 24,
        "submission_path": str(submission_path), "report_path": str(report_path),
        "tasks": {task_id: vars(outcome) for task_id, outcome in outcomes.items()},
    }
    sandbox_cli.startup_cleanup.assert_called_once_with(image_id="sha256:trusted")
    benchmark.assert_called_once_with(
        executor=sandbox_cli, store=benchmark.call_args.kwargs["store"], image_id="sha256:trusted",
        benchmark_dir=cli.DEFAULT_BENCHMARK_DIR, output_dir=output_dir, inputs_root=tmp_path / "inputs",
        published_root=tmp_path / "published", logs_root=tmp_path / "logs", fault_task_ids={"L2-06"},
    )
    grader.assert_called_once()
