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
from agent_app.eval_adapter import M2_TASK_IDS, run_m2_benchmark
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.storage.db import RunStore


REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def sandbox():
    root = config.RUNTIME_ROOT / f"integration-m2-gate-{uuid4().hex}"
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


def test_live_m2_eval_gate(sandbox):
    executor, store, image_id, root = sandbox
    output_dir = root / "eval"
    logs_root = root / "logs"
    with patch.object(executor, "run_container", wraps=executor.run_container) as run_container:
        submission_path, outcomes = run_m2_benchmark(
            executor=executor, store=store, image_id=image_id,
            benchmark_dir=REPO / "benchmark", output_dir=output_dir,
            inputs_root=root / "inputs", published_root=root / "published",
            logs_root=logs_root, fault_task_ids={"L2-06"},
        )

    report_path = output_dir / "report.json"
    evaluation = subprocess.run(
        [sys.executable, "benchmark/evaluate.py", str(submission_path), "--output", str(report_path)],
        cwd=REPO, capture_output=True, encoding="utf-8",
    )
    assert evaluation.returncode == 0, evaluation.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(report["runs"]) == 12
    graded = {run["task_id"]: run for run in report["runs"]}
    assert graded.keys() == outcomes.keys() == set(M2_TASK_IDS)
    trace_paths = {outcome.trace_path for outcome in outcomes.values()}
    assert len(trace_paths) == 12
    assert set(logs_root.glob("*.jsonl")) == trace_paths

    dsl_calls = Counter(
        call.args[0]["run_id"] for call in run_container.call_args_list
        if call.args[0]["mode"] == "dsl_run"
    )
    sessions = set()
    for task_id, outcome in outcomes.items():
        assert outcome.status == "completed", outcome.failure
        retry_count = 1 if task_id == "L2-06" else 0
        assert outcome.plan_retry_count == retry_count
        assert outcome.heal_count == 0
        assert outcome.dsl_run_count == 1
        assert outcome.container_triggered

        assert outcome.bundle is not None
        assert outcome.bundle.run_id == outcome.bundle.manifest.run_id == outcome.run_id
        row = store.get_run(outcome.run_id)
        assert row is not None
        assert row["status"] == "SUCCEEDED" and row["attempt"] == 1 and row["container_id"]
        sessions.add(row["session_id"])

        attempt, = graded[task_id]["attempts"]
        assert graded[task_id]["run_id"] == outcome.run_id
        assert attempt["passed"] is True, (task_id, attempt)
        assert attempt["verification_level"] == "verified_dsl"

        events = [json.loads(line) for line in outcome.trace_path.read_text(encoding="utf-8").splitlines()]
        assert [event["event_seq"] for event in events] == list(range(1, len(events) + 1))
        assert all(event["run_id"] == outcome.run_id and event["trace_id"] == outcome.trace_id for event in events)
        assert [event["state"] for event in events if event["event"] == "enter"] == [
            "PROFILE", *(["PLAN"] * (retry_count + 1)), "DSL_RUN", "VERIFY", "SYNTHESIZE",
        ]
        assert sum(event["event"] == "retry" for event in events) == retry_count
        assert events[-1]["event"] == "terminal" and events[-1]["status"] == "completed"
    assert dsl_calls == {outcome.run_id: 1 for outcome in outcomes.values()}
    assert len(sessions) == 12

    summary = report["summary"]
    assert summary["n"] == 12
    assert summary["pass_at_1"] == {"passed": 12, "rate": 1.0}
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
