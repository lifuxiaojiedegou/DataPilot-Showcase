"""Live paired experiment gates for the rebuilt and re-locked sandbox image."""

import json
import shutil
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest
from docker.errors import NotFound

from agent_app import config
from agent_app.eval_adapter import run_m3_paired_benchmark
from agent_app.eval_route_b import run_route_b_paired_eval
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.storage.db import RunStore


REPO = Path(__file__).resolve().parents[2]
TRACE_KEYS = {
    "trace_id", "run_id", "event_seq", "state", "event", "status", "attempt", "plan_retry_count", "heal_count",
    "reason_code", "error_fingerprint", "route", "verification_level", "started_at_utc", "duration_ms",
    "model_ms", "container_start_ms", "python_import_ms", "exec_ms", "collect_ms", "verify_ms", "cleanup_ms",
    "provider", "model_alias", "prompt_version", "schema_version", "input_tokens", "output_tokens",
    "usage_source", "model_call_count", "cost_usd", "pricing_version",
    "container_id", "container_triggered", "image_digest", "policy_version", "container_exit_code", "oom",
    "timeout", "cleanup_confirmed", "log_truncated", "artifacts", "audit_failure_category",
}


@pytest.fixture
def sandbox():
    root = config.RUNTIME_ROOT / f"integration-m3-seal-{uuid4().hex}"
    store = RunStore(root / "db.sqlite")
    with closing(docker_client()) as client:
        image = resolve_trusted_image(client)
        with SandboxExecutor(client, store, root / "staging") as executor:
            executor.startup_cleanup(image_id=image.id)
            try:
                yield {
                    "executor": executor, "store": store, "image_id": image.id,
                    "inputs_root": root / "inputs", "published_root": root / "published",
                    "logs_root": root / "logs", "output_dir": root / "eval",
                }
            finally:
                if executor.admission_open and not store.list_unfinished_runs():
                    shutil.rmtree(root)


def _assert_clean(executor, store):
    assert not store.list_unfinished_runs()
    assert not executor.client.containers.list(
        all=True, filters={"label": f"{config.APP_LABEL_KEY}={config.APP_LABEL_VALUE}"},
    )
    assert not list(executor.staging_root.iterdir())


def _assert_zero_hallucination(variant):
    numeric = variant["numeric_hallucination"]
    assert numeric["tasks"]["rate"] == numeric["claims"]["rate"] == 0.0


def test_live_route_b_paired_seal_gate(sandbox):
    path, report = run_route_b_paired_eval(**sandbox, repeats=1)
    assert json.loads(path.read_text(encoding="utf-8")) == report
    assert report["denominator"]["independent_of_24_task_benchmark"]
    assert report["denominator"]["n"] == 6
    off, on = (report["variants"][name] for name in ("self_heal_off", "self_heal_on"))
    assert off["pass_at_1"] == off["pass_at_3"] == on["pass_at_1"] == {"passed": 1, "rate": 1 / 6}
    assert on["pass_at_3"] == {"passed": 4, "rate": 4 / 6}
    assert on["recovery_rate"] == {"recovered": 3, "total": 4, "rate": 0.75}
    assert report["paired_deltas"]["pass_at_3_pp_delta"] == 50
    assert report["paired_deltas"]["recovery_rate_pp_delta"] == 75
    assert [run["heal_count"] for run in on["runs"]] == [0, 1, 1, 2, 1, 0]
    assert [run["first_pass_attempt"] for run in on["runs"]] == [1, 2, 2, 3, None, None]
    assert on["runs"][-1]["reason_code"] == "RESOURCE_LIMIT"
    executor = sandbox["executor"]
    for variant in (off, on):
        _assert_zero_hallucination(variant)
        for run in variant["runs"]:
            events = [json.loads(line) for line in Path(run["trace_path"]).read_text(encoding="utf-8").splitlines()]
            assert all(event.keys() == TRACE_KEYS for event in events)
            terminal = events[-1]
            assert terminal["event"] == "terminal"
            assert terminal["artifacts"] == run["artifacts"]
            assert len(run["attempts"]) == run["heal_count"] + 1
            for event in events:
                if event["event"] == "exit" and event["container_id"]:
                    assert event["cleanup_confirmed"] is True
                    with pytest.raises(NotFound):
                        executor.client.containers.get(event["container_id"])
            if run["first_pass_attempt"] is None:
                assert not run["artifacts"]
                assert terminal["audit_failure_category"] is not None
                continue
            assert run["verification_level"] == "sandbox_audited" and run["disclosure_present"]
            execution = next(event for event in reversed(events) if event["state"] == "SANDBOX_RUN" and event["event"] == "exit")
            assert execution["container_exit_code"] == 0
            for key in ("container_start_ms", "python_import_ms", "exec_ms", "collect_ms", "cleanup_ms"):
                assert execution[key] is not None and execution[key] >= 0
            for key in ("oom", "timeout", "log_truncated"):
                assert execution[key] is False
            verify = next(event for event in reversed(events) if event["state"] == "VERIFY" and event["event"] == "exit")
            assert verify["verify_ms"] >= 0 and verify["artifacts"] == run["artifacts"]
    _assert_clean(executor, sandbox["store"])


def test_live_m3_plan_retry_paired_seal_gate(sandbox):
    path, report = run_m3_paired_benchmark(**sandbox, benchmark_dir=REPO / "benchmark", repeats=1)
    assert json.loads(path.read_text(encoding="utf-8")) == report
    off, on = (report["variants"][name] for name in ("plan_retry_off", "plan_retry_on"))
    assert off["pass_at_1"] == {"passed": 22, "rate": 22 / 24}
    assert on["pass_at_1"] == {"passed": 24, "rate": 1.0}
    assert {run["task_id"] for run in off["runs"] if run["first_pass_attempt"] is None} == {"L3-06", "L4-04"}
    assert report["paired_deltas"]["pass_at_1_pp_delta"] == 100 * 2 / 24
    for variant, published in ((off, 19), (on, 21)):
        _assert_zero_hallucination(variant)
        assert variant["verification_levels"] == {"verified_dsl": published, "sandbox_audited": 0}
        assert variant["heal_count_is_zero"]
        assert all(run["heal_count"] == 0 for run in variant["runs"])
        assert set(variant["by_level"]) == {"L1", "L2", "L3", "L4"}
        assert sum(variant["latency_ms"][key]["n"] for key in ("container_triggered", "no_container")) == 24
    _assert_clean(sandbox["executor"], sandbox["store"])
