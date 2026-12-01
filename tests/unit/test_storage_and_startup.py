import os
import shutil
import sqlite3
import stat
import subprocess
import sys
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from docker.errors import APIError, NotFound
from requests.exceptions import ConnectionError as RequestsConnectionError
from urllib3.exceptions import ReadTimeoutError

from agent_app import config
from agent_app.sandbox import executor as executor_module
from agent_app.sandbox.executor import RunResult, SandboxExecutor, SandboxInfraError
from agent_app.sandbox.policy import PolicyDenied
from agent_app.sandbox.python_runner import _classify_result
from agent_app.storage.db import RunStore


@pytest.fixture
def store(tmp_path):
    db = RunStore(tmp_path / "db.sqlite")
    db.init_db()
    return db


@pytest.fixture
def make_executor(store, tmp_path):
    with ExitStack() as stack:
        def make(client, staging, *, run_store=store):
            return stack.enter_context(
                SandboxExecutor(client, run_store, staging, lock_path=tmp_path / ".sandbox.lock")
            )

        yield make


def test_run_transitions(store, tmp_path):
    store.create_run("run", session_id="session", attempt=2)
    assert [row["run_id"] for row in store.list_unfinished_runs()] == ["run"]
    assert store.get_run("run")["container_id"] is None

    stage = tmp_path / "attempt"
    store.attach_container("run", "container", stage)
    store.finish_run("run", "FAILED", "TIMEOUT", "Execution deadline reached")
    run = store.get_run("run")
    assert (run["status"], run["error_code"], run["error_hint"]) == (
        "FAILED", "TIMEOUT", "Execution deadline reached"
    )
    assert (run["attempt"], run["container_id"], run["staging_dir"]) == (
        2, "container", str(stage)
    )
    created = datetime.fromisoformat(run["created_at_utc"])
    finished = datetime.fromisoformat(run["finished_at_utc"])
    assert created.utcoffset() == finished.utcoffset() == timedelta(0)
    assert finished >= created
    assert run["updated_at_utc"] == run["finished_at_utc"]
    assert store.list_unfinished_runs() == []
    store.mark_runs_interrupted(["run"])
    assert store.get_run("run")["status"] == "FAILED"
    with pytest.raises(ValueError):
        store.finish_run("run", "SUCCEEDED")


def test_publish_run_artifacts_rolls_back_status_and_partial_batch(store, tmp_path):
    store.create_run("run", session_id="session")
    artifact = ("manifest.json", "a" * 64, 1, tmp_path / "manifest.json")

    with pytest.raises(sqlite3.IntegrityError):
        store.publish_run_artifacts("run", [artifact, artifact])

    run = store.get_run("run")
    assert (run["status"], run["finished_at_utc"]) == ("RUNNING", None)
    assert store.list_artifacts("run") == []

    store.publish_run_artifacts("run", [artifact])
    run = store.get_run("run")
    assert run["status"] == "SUCCEEDED" and run["finished_at_utc"] is not None
    assert [row["name"] for row in store.list_artifacts("run")] == ["manifest.json"]
    with pytest.raises(ValueError):
        store.publish_run_artifacts("run", [artifact])


def fake_docker(*, removable=True):
    containers = {}
    client = Mock()

    def get(container_id):
        if container_id not in containers:
            raise NotFound(container_id)
        return containers[container_id]

    def add(container_id, *, labeled=True):
        container = Mock(id=container_id)
        container.status = "running"
        container.attrs = {"State": {"Running": True}}
        if removable:
            container.remove.side_effect = lambda *, force: containers.pop(container_id)
        containers[container_id] = container
        if labeled:
            client.containers.list.return_value.append(container)
        return container

    client.containers.list.return_value = []
    client.containers.get.side_effect = get
    return client, add


def test_startup_cleans_labeled_and_recorded_containers(store, tmp_path, make_executor):
    client, add = fake_docker()
    orphan = add("orphan")
    recorded = add("recorded", labeled=False)
    staging = tmp_path / "staging"
    recorded_stage = staging / "recorded"
    pending_stage = staging / "pending"
    orphaned_inputs = staging / "unrecorded" / "in"
    failed_stage = staging / "failed"
    recorded_stage.mkdir(parents=True)
    pending_stage.mkdir()
    orphaned_inputs.mkdir(parents=True)
    failed_stage.mkdir()
    (orphaned_inputs / "input.csv").write_text("secret\n123\n", encoding="utf-8")
    (recorded_stage / "result.json").write_text("{}", encoding="utf-8")
    store.create_run("recorded-run", session_id="session")
    store.attach_container("recorded-run", "recorded", recorded_stage)
    store.create_run("pending-run", session_id="session", staging_dir=pending_stage)
    store.create_run("failed-run", session_id="session", staging_dir=failed_stage)
    store.finish_run("failed-run", "FAILED", "TIMEOUT")

    fresh = make_executor(client, staging)
    assert not fresh.admission_open
    fresh.startup_cleanup(run_preflight=False)

    assert fresh.admission_open
    assert client.containers.list.call_args.kwargs["all"] is True
    assert "app=agent-sandbox" in client.containers.list.call_args.kwargs["filters"]["label"]
    for container in (orphan, recorded):
        container.kill.assert_called_once()
        container.remove.assert_called_once_with(force=True)
        with pytest.raises(NotFound):
            client.containers.get(container.id)
    assert store.list_unfinished_runs() == []
    for run_id in ("recorded-run", "pending-run"):
        run = store.get_run(run_id)
        assert run["status"] == run["error_code"] == "INTERRUPTED"
        assert run["finished_at_utc"] is not None
        assert run["staging_dir"] is None
    failed_run = store.get_run("failed-run")
    assert (failed_run["status"], failed_run["staging_dir"]) == ("FAILED", None)
    assert list(staging.iterdir()) == []


def test_startup_rejects_orphaned_staging_link(store, tmp_path, make_executor):
    client, _ = fake_docker()
    staging = tmp_path / "staging"
    staging.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    link = staging / "orphaned-link"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)
    executor = make_executor(client, staging)

    with pytest.raises(SandboxInfraError, match="Unsafe staging directory"):
        executor.startup_cleanup(run_preflight=False)

    assert not executor.admission_open
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_startup_recovers_reserved_model_usage_without_losing_budget_charges(store, tmp_path, make_executor):
    def reserve(run_id, attempt=1, stage="PLAN"):
        return store.reserve_model_usage(
            run_id=run_id, stage=stage, attempt=attempt, transport_retry=False,
            provider="provider", model_alias="model", prompt_version="prompt", schema_version="schema",
            pricing_version="price", input_tokens=100, output_tokens=50, upper_cost=Decimal("0.001"),
            billed=True, enforce_daily_for_unbilled=False, check_budget=lambda *_: None,
            clock=lambda: datetime(2026, 6, 1, tzinfo=UTC),
        )[0]

    reserve("model-only")
    reserve("model-only", attempt=2)
    reserve("healing-run", stage="SELF_HEAL")
    reserve("succeeded-run")
    finalized = reserve("completed-call")
    store.finalize_model_usage(
        finalized, run_id="completed-call", input_tokens=50, output_tokens=9,
        input_tokens_observed=True, output_tokens_observed=True,
        cost_usd=Decimal("0.0003"), billed=True, usage_source="provider", status="succeeded",
    )
    store.create_run("healing-run", session_id="session")
    store.finish_run("healing-run", "FAILED", "COLUMN_MISMATCH")
    store.create_run("succeeded-run", session_id="session")
    store.finish_run("succeeded-run", "SUCCEEDED")
    before = store.get_daily_model_usage("2026-06-01")
    client, _ = fake_docker()
    executor = make_executor(client, tmp_path / "staging")
    executor.startup_cleanup(run_preflight=False)

    for run_id in ("model-only", "healing-run", "succeeded-run"):
        for row in store.get_run_model_usage(run_id)["rows"]:
            assert (row["status"], row["usage_source"]) == ("uncertain", "estimated")
            assert (row["input_tokens_observed"], row["output_tokens_observed"]) == (0, 0)
            assert (row["input_tokens"], row["output_tokens"], row["cost_usd"]) == (100, 50, "0.001")
    assert store.get_daily_model_usage("2026-06-01") == before == (5, Decimal("0.0043"))
    interrupted = store.get_run("model-only")
    assert (interrupted["status"], interrupted["attempt"], interrupted["error_code"], interrupted["error_hint"]) == (
        "INTERRUPTED", 2, "INTERRUPTED", "Host exited during model request",
    )
    assert interrupted["finished_at_utc"] is not None
    healed = store.get_run("healing-run")
    assert (healed["session_id"], healed["status"], healed["attempt"], healed["error_code"]) == (
        "session", "INTERRUPTED", 2, "INTERRUPTED",
    )
    assert healed["error_hint"] == "Host exited during model request"
    assert healed["finished_at_utc"] is not None
    assert store.get_run("succeeded-run")["status"] == "SUCCEEDED"
    assert store.get_run("completed-call") is None
    assert store.recover_orphaned_model_reservations() == []


def test_startup_keeps_admission_closed_without_confirmed_removal(store, tmp_path, make_executor):
    client, add = fake_docker(removable=False)
    add("still-present")
    staging = tmp_path / "staging"
    stage = staging / "preserve"
    stage.mkdir(parents=True)
    store.create_run("run", session_id="session")
    store.attach_container("run", "still-present", stage)
    fresh = make_executor(client, staging)

    with pytest.raises(SandboxInfraError) as error:
        fresh.startup_cleanup(run_preflight=False)

    assert error.value.code == "INFRA_ERROR"
    assert not fresh.admission_open
    assert store.get_run("run")["status"] == "RUNNING"
    assert stage.is_dir()


def test_startup_retries_interrupted_staging_after_cleanup_failure(
    store, tmp_path, make_executor, monkeypatch,
):
    client, _ = fake_docker()
    staging = tmp_path / "staging"
    stage = staging / "pending"
    stage.mkdir(parents=True)
    store.create_run("run", session_id="session", staging_dir=stage)
    executor = make_executor(client, staging)
    monkeypatch.setattr(executor, "_remove_staging", Mock(side_effect=PermissionError("blocked")))

    with pytest.raises(SandboxInfraError):
        executor.startup_cleanup(run_preflight=False)
    assert not executor.admission_open
    assert store.get_run("run")["status"] == "INTERRUPTED"
    assert store.get_run("run")["staging_dir"] == str(stage)

    fresh = make_executor(client, staging)
    fresh.startup_cleanup(run_preflight=False)
    assert fresh.admission_open
    assert store.get_run("run")["staging_dir"] is None
    assert not stage.exists()


def test_startup_lock_rejects_second_executor_before_cleanup(tmp_path, make_executor):
    client, _ = fake_docker()
    active = make_executor(client, tmp_path / "active")
    active.startup_cleanup(run_preflight=False)
    contender_client, contender_store = Mock(), Mock()
    contender = make_executor(contender_client, tmp_path / "contender", run_store=contender_store)

    with pytest.raises(SandboxInfraError, match="^Sandbox process lock is already held$") as error:
        contender.startup_cleanup(run_preflight=False)

    assert error.value.code == "INFRA_ERROR"
    assert not contender.admission_open
    assert contender_client.mock_calls == contender_store.mock_calls == []
    active.close()
    assert not active.admission_open
    successor = make_executor(client, tmp_path / "successor")
    successor.startup_cleanup(run_preflight=False)
    assert successor.admission_open


def test_startup_lock_rejects_child_process_before_cleanup(tmp_path, make_executor):
    client, _ = fake_docker()
    active = make_executor(client, tmp_path / "active")
    active.startup_cleanup(run_preflight=False)
    child = subprocess.run(
        [
            sys.executable, "-c",
            """
import sys
from pathlib import Path
from unittest.mock import Mock
from agent_app.sandbox.executor import SandboxExecutor, SandboxInfraError

client, store = Mock(), Mock()
with SandboxExecutor(client, store, Path(sys.argv[1]), lock_path=Path(sys.argv[2])) as executor:
    try:
        executor.startup_cleanup(run_preflight=False)
    except SandboxInfraError as error:
        assert error.code == "INFRA_ERROR"
        assert str(error) == "Sandbox process lock is already held"
        assert not executor.admission_open
        assert client.mock_calls == store.mock_calls == []
    else:
        raise AssertionError("Child acquired the active executor's lock")
""",
            str(tmp_path / "child"), str(tmp_path / ".sandbox.lock"),
        ],
        capture_output=True, text=True, timeout=10,
    )

    assert child.returncode == 0, child.stdout + child.stderr
    assert active.admission_open


def test_failed_preflight_keeps_admission_closed_and_releases_lock(tmp_path, make_executor, monkeypatch):
    client, _ = fake_docker()
    executor = make_executor(client, tmp_path / "staging")

    def failed_probe(*args, **kwargs):
        assert not executor.admission_open
        return RunResult(
            run_id="preflight", image_digest="sha256:image",
            error_code="RESOURCE_LIMIT", error_hint="Probe failed",
        )

    probe = Mock(side_effect=failed_probe)
    monkeypatch.setattr(executor, "_run", probe)
    with pytest.raises(SandboxInfraError) as error:
        executor.startup_cleanup(image_id="sha256:image")

    assert error.value.code == "INFRA_ERROR"
    probe.assert_called_once()
    assert not executor.admission_open
    fresh = make_executor(client, tmp_path / "staging")
    fresh.startup_cleanup(run_preflight=False)
    assert fresh.admission_open


def test_remove_staging_with_read_only_output(tmp_path, make_executor):
    executor = make_executor(Mock(), tmp_path / "staging")
    stage = executor.staging_root / "run"
    out = stage / "out"
    out.mkdir(parents=True)
    result = out / "result.json"
    result.write_text("{}", encoding="utf-8")
    result.chmod(stat.S_IREAD)
    try:
        executor._remove_staging(stage)
    finally:
        if result.exists():
            result.chmod(stat.S_IREAD | stat.S_IWRITE)
    assert not stage.exists()


@pytest.fixture
def safe_staging():
    root = config.RUNTIME_ROOT / f"unit-{uuid4().hex}"
    staging = root / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        yield staging
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.mark.parametrize(
    ("removable", "kill_fails"),
    [
        pytest.param(True, False, id="confirmed"),
        pytest.param(False, False, id="unconfirmed"),
        pytest.param(True, True, id="confirmed-despite-kill-error"),
    ],
)
def test_run_timeout_preserves_telemetry_when_removal_fails(
    store, safe_staging, make_executor, monkeypatch, removable, kill_fails,
):
    client, add = fake_docker(removable=removable)
    sandbox = make_executor(client, safe_staging)
    sandbox.startup_cleanup(run_preflight=False)
    container = add("timed-out", labeled=False)
    if kill_fails:
        container.kill.side_effect = APIError("Could not kill container")
    container.attrs["State"] = {"ExitCode": 137, "OOMKilled": False}
    container.attach.return_value = (frame for frame in ())
    client.containers.create.return_value = container
    collected = Mock()
    monkeypatch.setattr(executor_module, "collect_outputs", collected)
    monkeypatch.setattr(executor_module, "verify_container_config", Mock())
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(executor_module, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def check_start():
        run, = store.list_unfinished_runs()
        assert run["container_id"] == container.id
        assert run["staging_dir"]
        clock.now += 2

    container.start.side_effect = check_start
    result = sandbox.run_container(
        {"mode": "smoke", "action": "probe_sleep"}, image_id="sha256:image", timeout=1,
    )

    collected.assert_not_called()
    container.kill.assert_called_once()
    container.remove.assert_called_once_with(force=True)
    client.containers.get.assert_called_once_with(container.id)
    run = store.get_run(result.run_id)
    assert result.timeout
    assert result.cleanup_confirmed is removable
    if removable:
        assert result.error_code == run["error_code"] == "TIMEOUT"
        assert run["status"] == "FAILED"
        assert not result.staging_dir.exists()
        assert sandbox.admission_open
    else:
        assert result.error_code == "INFRA_ERROR"
        assert run["status"] == "RUNNING"
        assert result.staging_dir.is_dir()
        assert not sandbox.admission_open


@pytest.mark.parametrize(("oom_killed", "error_code", "python_code"), [
    (False, "EXEC_ERROR", "TYPE_ERROR"), (True, "RESOURCE_LIMIT", "RESOURCE_LIMIT"),
])
def test_exit_137_uses_docker_oom_flag(safe_staging, make_executor, monkeypatch, oom_killed, error_code, python_code):
    client, add = fake_docker()
    sandbox = make_executor(client, safe_staging)
    sandbox.startup_cleanup(run_preflight=False)
    container = add("exited", labeled=False)
    container.attrs["State"] = {"Running": False, "ExitCode": 137, "OOMKilled": oom_killed}
    container.attach.return_value = (frame for frame in ())
    client.containers.create.return_value = container
    monkeypatch.setattr(executor_module, "verify_container_config", Mock())

    result = sandbox.run_container({"mode": "python_run"}, image_id="sha256:image")

    assert (result.exit_code, result.oom, result.error_code) == (137, oom_killed, error_code)
    assert _classify_result(result)[0] == python_code
    assert result.container_triggered and result.cleanup_confirmed


def test_keyboard_interrupt_cancels_run_and_is_reraised(store, safe_staging, make_executor, monkeypatch):
    client, add = fake_docker()
    sandbox = make_executor(client, safe_staging)
    sandbox.startup_cleanup(run_preflight=False)
    container = add("interrupted", labeled=False)
    container.attach.return_value = (frame for frame in ())
    client.containers.create.return_value = container
    monkeypatch.setattr(executor_module, "verify_container_config", Mock())
    monkeypatch.setattr(sandbox, "_wait", Mock(side_effect=KeyboardInterrupt))
    run_ids = []

    def capture_run():
        run, = store.list_unfinished_runs()
        run_ids.append(run["run_id"])

    container.start.side_effect = capture_run
    with pytest.raises(KeyboardInterrupt):
        sandbox.run_container({"mode": "smoke", "action": "probe_sleep"}, image_id="sha256:image")

    run = store.get_run(run_ids[0])
    assert (run["status"], run["error_code"], run["error_hint"]) == (
        "CANCELLED", "CANCELLED", "Interrupted by keyboard",
    )
    assert list(safe_staging.iterdir()) == []
    container.kill.assert_called_once()
    container.remove.assert_called_once_with(force=True)


def test_finish_requires_zero_exit_code(store, tmp_path, make_executor):
    executor = make_executor(Mock(), tmp_path / "staging")
    store.create_run("missing-exit", session_id="session")
    executor._collect_and_finish(RunResult(run_id="missing-exit", image_digest="sha256:image"), True)
    assert store.get_run("missing-exit")["status"] == "FAILED"


@pytest.mark.parametrize(
    ("exit_code", "status"), [(0, "RUNNING"), (2, "FAILED")],
)
def test_deferred_sandbox_run_finalizes_only_failures(
    store, safe_staging, make_executor, monkeypatch, exit_code, status,
):
    client, add = fake_docker()
    sandbox = make_executor(client, safe_staging)
    sandbox.startup_cleanup(run_preflight=False)
    container = add("dsl", labeled=False)
    container.attach.return_value = (frame for frame in ())
    container.attrs["State"] = {"ExitCode": exit_code, "OOMKilled": False}
    client.containers.create.return_value = container
    monkeypatch.setattr(executor_module, "verify_container_config", Mock())

    def write_result():
        run, = store.list_unfinished_runs()
        stage, = safe_staging.iterdir()
        assert run["staging_dir"] == str(stage)
        assert run["run_id"] == "run_explicit"
        (stage / "out" / "result.json").write_text("{}", encoding="utf-8")

    container.start.side_effect = write_result
    result = sandbox.run_container(
        {"mode": "dsl_run"}, image_id="sha256:image", finalize_on_success=False, run_id="run_explicit",
    )

    assert result.run_id == "run_explicit"
    run = store.get_run(result.run_id)
    assert run["status"] == status
    assert ("result.json" in result.outputs) == (exit_code == 0)
    assert (run["finished_at_utc"] is None) == (exit_code == 0)
    assert not result.staging_dir.exists()


@pytest.mark.parametrize(
    ("mode", "limit"),
    [("profile", config.TIMEOUT_PROFILE_SEC), ("dsl_run", config.TIMEOUT_EXEC_SEC)],
)
def test_timeout_is_clamped_and_counts_container_start(
    mode, limit, safe_staging, make_executor, monkeypatch,
):
    client, add = fake_docker()
    sandbox = make_executor(client, safe_staging)
    sandbox.startup_cleanup(run_preflight=False)
    container = add("slow-start", labeled=False)
    container.attach.return_value = (frame for frame in ())
    client.containers.create.return_value = container
    monkeypatch.setattr(executor_module, "verify_container_config", Mock())

    clock = SimpleNamespace(now=100.0)

    def slow_start():
        clock.now += limit + 1

    container.start.side_effect = slow_start
    monkeypatch.setattr(executor_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    result = sandbox.run_container({"mode": mode}, image_id="sha256:image", timeout=limit * 2)

    assert result.error_code == "TIMEOUT"
    container.wait.assert_not_called()


def test_negative_timeout_is_denied_before_container_creation(safe_staging, make_executor):
    client, _ = fake_docker()
    sandbox = make_executor(client, safe_staging)
    sandbox.startup_cleanup(run_preflight=False)
    with pytest.raises(PolicyDenied, match="(?i)timeout"):
        sandbox.run_container({"mode": "profile"}, image_id="sha256:image", timeout=-1)
    client.containers.create.assert_not_called()
    assert list(safe_staging.iterdir()) == []


@pytest.mark.parametrize("expired_on_entry", [False, True])
def test_absolute_deadline_prevents_late_container_start(safe_staging, make_executor, monkeypatch, expired_on_entry):
    client, add = fake_docker()
    sandbox = make_executor(client, safe_staging)
    sandbox.startup_cleanup(run_preflight=False)
    container = add("slow-create", labeled=False)
    clock = SimpleNamespace(now=100.0)

    def slow_create(**kwargs):
        clock.now += 2
        return container

    client.containers.create.side_effect = slow_create
    monkeypatch.setattr(executor_module, "verify_container_config", Mock())
    monkeypatch.setattr(executor_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    result = sandbox.run_container(
        {"mode": "profile"}, image_id="sha256:image", deadline_monotonic=100.0 if expired_on_entry else 101.0,
    )
    assert result.error_code == "TIMEOUT" and result.timeout
    container.start.assert_not_called()
    assert client.containers.create.call_count == int(not expired_on_entry)
    if not expired_on_entry:
        container.remove.assert_called_once_with(force=True)
        container.kill.assert_not_called()


def test_log_reader_keeps_head_and_tail_and_signals_combined_limit():
    half = config.LOG_STREAM_HEAD_TAIL_BYTES // 2
    container = Mock()
    container.attach.return_value = (
        frame for frame in [
            (b"A" * half, b"err"),
            (b"B" * config.LOG_TOTAL_MAX_BYTES, None),
            (b"after limit", None),
        ]
    )
    reader = executor_module._LogReader(container)
    assert reader.done.wait(1)
    assert reader.exceeded.is_set()
    assert reader.truncated
    assert reader.snapshot() == (b"A" * half + b"B" * half, b"err")


def test_completed_run_retains_import_metric_after_stderr_truncation(
    safe_staging, make_executor, monkeypatch,
):
    client, add = fake_docker()
    sandbox = make_executor(client, safe_staging)
    sandbox.startup_cleanup(run_preflight=False)
    container = add("metric", labeled=False)
    container.attrs["State"] = {"Running": False, "ExitCode": 0, "OOMKilled": False}
    container.attach.return_value = (
        frame for frame in (
            (None, b"x" * config.LOG_STREAM_HEAD_TAIL_BYTES),
            (None, b"\nSANDBOX_METRIC:python_import_ms=2.375\n"),
        )
    )
    client.containers.create.return_value = container
    monkeypatch.setattr(executor_module, "verify_container_config", Mock())
    monkeypatch.setattr(executor_module, "collect_outputs", Mock(return_value={}))

    result = sandbox.run_container({"mode": "profile"}, image_id="sha256:image")

    assert result.error_code is None
    assert result.python_import_ms == 2.375
    assert result.log_truncated and result.cleanup_confirmed
    assert not result.timeout


@pytest.mark.parametrize("invalid", [b"nan", b"inf", b"-0.5", b"invalid"])
def test_import_metric_ignores_invalid_duration(invalid):
    assert executor_module._python_import_ms(b"SANDBOX_METRIC:python_import_ms=" + invalid) is None


def test_wait_timeout_recognizes_windows_npipe_read_timeout():
    direct = ReadTimeoutError(None, "/", "Read timed out.")
    wrapped = RequestsConnectionError(direct)
    assert executor_module._is_wait_timeout(direct)
    assert executor_module._is_wait_timeout(wrapped)
    assert not executor_module._is_wait_timeout(RequestsConnectionError("daemon disconnected"))
