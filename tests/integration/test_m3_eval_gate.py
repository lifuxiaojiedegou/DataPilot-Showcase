import json
import shutil
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from agent_app import config
from agent_app.eval_adapter import M3_TASK_IDS, run_m3_benchmark
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.schemas import BoundaryAnswer
from agent_app.storage.db import RunStore


REPO = Path(__file__).resolve().parents[2]
_PLANNING_DECISION_TASKS = frozenset({"L4-01", "L4-02", "L4-05"})


@pytest.fixture
def sandbox():
    root = config.RUNTIME_ROOT / f"integration-m3-gate-{uuid4().hex}"
    store = RunStore(root / "db.sqlite")
    with closing(docker_client()) as client:
        image = resolve_trusted_image(client)
        with SandboxExecutor(client, store, root / "staging") as executor:
            executor.startup_cleanup(image_id=image.id)
            try:
                yield executor, store, image.id, root
            finally:
                if executor.admission_open and not store.list_unfinished_runs():
                    shutil.rmtree(root)


def test_live_m3_24_task_eval_gate(sandbox):
    executor, store, image_id, root = sandbox
    output_dir = root / "eval"
    logs_root = root / "logs"
    with patch.object(executor, "run_container", wraps=executor.run_container) as run_container:
        submission_path, outcomes = run_m3_benchmark(
            executor=executor, store=store, image_id=image_id,
            benchmark_dir=REPO / "benchmark", output_dir=output_dir,
            inputs_root=root / "inputs", published_root=root / "published",
            logs_root=logs_root, fault_task_ids={"L3-06", "L4-04"},
        )

    report_path = output_dir / "report.json"
    evaluation = subprocess.run(
        [sys.executable, "benchmark/evaluate.py", str(submission_path), "--output", str(report_path)],
        cwd=REPO, capture_output=True, encoding="utf-8",
    )
    assert evaluation.returncode == 0, evaluation.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(report["runs"]) == 24
    graded = {run["task_id"]: run for run in report["runs"]}
    assert graded.keys() == outcomes.keys() == set(M3_TASK_IDS)
    trace_paths = {outcome.trace_path for outcome in outcomes.values()}
    assert len(trace_paths) == 24
    assert set(logs_root.glob("*.jsonl")) == trace_paths

    dsl_calls = Counter(
        call.args[0]["run_id"] for call in run_container.call_args_list
        if call.args[0]["mode"] == "dsl_run"
    )
    sessions = set()
    for task_id, outcome in outcomes.items():
        assert outcome.status == "completed", (task_id, outcome.failure)
        retry_count = 1 if task_id in {"L3-06", "L4-04"} else 0
        assert outcome.plan_retry_count == retry_count
        assert outcome.heal_count == 0
        is_planning_decision = task_id in _PLANNING_DECISION_TASKS
        assert outcome.dsl_run_count == (0 if is_planning_decision else 1)

        row = store.get_run(outcome.run_id)
        assert row is not None and row["status"] == "SUCCEEDED"
        sessions.add(row["session_id"])

        attempt, = graded[task_id]["attempts"]
        assert graded[task_id]["run_id"] == outcome.run_id
        assert attempt["passed"] is True, (task_id, attempt)
        assert attempt["verification_level"] == (None if is_planning_decision else "verified_dsl")

        if is_planning_decision:
            assert outcome.bundle is None
            assert isinstance(outcome.answer, BoundaryAnswer)
            assert outcome.answer.published is None
        else:
            assert outcome.bundle is not None
            assert outcome.bundle.run_id == outcome.bundle.manifest.run_id == outcome.run_id
            assert row["container_id"]
            if task_id.startswith("L4-"):
                assert isinstance(outcome.answer, BoundaryAnswer)
                assert outcome.answer.published is not None

        events = [json.loads(line) for line in outcome.trace_path.read_text(encoding="utf-8").splitlines()]
        assert [event["event_seq"] for event in events] == list(range(1, len(events) + 1))
        expected_enters = (
            ["PROFILE", *(["PLAN"] * (retry_count + 1))]
            if is_planning_decision
            else ["PROFILE", *(["PLAN"] * (retry_count + 1)), "DSL_RUN", "VERIFY", "SYNTHESIZE"]
        )
        assert [event["state"] for event in events if event["event"] == "enter"] == expected_enters
        assert events[-1]["event"] == "terminal" and events[-1]["status"] == "completed"

    expected_dsl = {
        outcome.run_id: 1 for task_id, outcome in outcomes.items() if task_id not in _PLANNING_DECISION_TASKS
    }
    assert dsl_calls == expected_dsl
    assert len(sessions) == 24

    summary = report["summary"]
    assert summary["n"] == 24
    assert summary["pass_at_1"] == {"passed": 24, "rate": 1.0}
    assert summary["verification_levels"] == {"sandbox_audited": 0, "verified_dsl": 21}
    numeric = summary["numeric_hallucination"]
    assert numeric["tasks"]["bad"] == numeric["claims"]["bad"] == 0
    coverage = numeric["coverage"]
    assert coverage["covered"] == coverage["total"] > 0
    assert summary["average_retries"] == 0.0
    assert not store.list_unfinished_runs()
    assert not executor.client.containers.list(
        all=True, filters={"label": f"{config.APP_LABEL_KEY}={config.APP_LABEL_VALUE}"},
    )
    assert not list(executor.staging_root.iterdir())
