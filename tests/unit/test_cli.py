import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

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
        report_path.write_text(json.dumps({"summary": {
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
