"""Live Docker Desktop smoke gates shared by the CLI and integration tests."""

import errno
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import docker
from docker.errors import ImageNotFound, NotFound

from agent_app import config

from .executor import RunResult, SandboxExecutor, SandboxInfraError
from .policy import container_kwargs, verify_container_config


def docker_client():
    # The SDK does not read the Docker CLI's selected context.
    endpoint = subprocess.check_output(
        ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
        text=True,
    ).strip()
    if not endpoint.startswith(("npipe://", "unix://")):
        raise SandboxInfraError("INFRA_ERROR", "Select a local Docker Engine context")
    return docker.DockerClient(
        base_url=endpoint,
        timeout=int(max(config.TIMEOUT_PROFILE_SEC, config.TIMEOUT_EXEC_SEC) + 10),
    )


def ensure_image(client):
    try:
        return client.images.get(config.SANDBOX_IMAGE)
    except ImageNotFound:
        repo = Path(__file__).resolve().parents[3]
        subprocess.run(
            ["docker", "build", "-f", "docker/sandbox/Dockerfile", "-t", config.SANDBOX_IMAGE, "."],
            cwd=repo,
            check=True,
        )
        return client.images.get(config.SANDBOX_IMAGE)


def resolve_trusted_image(client, *, lock_path=config.IMAGE_LOCK_PATH):
    mismatch = "Sandbox image digest does not match docker/sandbox/image-lock.json"
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SandboxInfraError("INFRA_ERROR", mismatch) from exc
    if not isinstance(lock, dict):
        raise SandboxInfraError("INFRA_ERROR", mismatch)
    locked_id = lock.get("image_id", "")
    if locked_id == "":
        return ensure_image(client)
    if not isinstance(locked_id, str) or not locked_id.startswith("sha256:") or len(locked_id) == 7:
        raise SandboxInfraError("INFRA_ERROR", mismatch)
    try:
        locked_image = client.images.get(locked_id)
        tagged_image = client.images.get(config.SANDBOX_IMAGE)
    except NotFound as exc:
        raise SandboxInfraError("INFRA_ERROR", mismatch) from exc
    if locked_image.id != locked_id or tagged_image.id != locked_id:
        raise SandboxInfraError("INFRA_ERROR", mismatch)
    return locked_image


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _gone(client, container_id: str) -> None:
    try:
        client.containers.get(container_id)
    except NotFound:
        return
    raise AssertionError(f"Container still exists: {container_id}")


def _probe(executor, image_id, action, *, expected=None, timeout=None, inputs=None, **params) -> RunResult:
    result = executor.run_container(
        {"mode": "smoke", "action": action, **params},
        image_id=image_id, inputs=inputs, timeout=timeout, session_id="smoke",
    )
    stderr = result.stderr.decode("utf-8", errors="replace")
    _check(
        result.error_code == expected,
        f"{action} expected {expected or 'success'}, got {result.error_code}: {result.error_hint}\n{stderr}",
    )
    _check(result.container_id is not None, f"{action} did not create a container")
    _gone(executor.client, result.container_id)
    _check(result.staging_dir is not None and not result.staging_dir.exists(), f"{action} left staging behind")
    return result


def _environment(executor, image_id):
    return _probe(executor, image_id, "probe_env", inputs={"probe.txt": b"m1-smoke\n"})


def _timing(result: RunResult) -> str:
    return (
        f"start={result.container_start_ms:.1f} ms, exec={result.exec_ms:.1f} ms, "
        f"collect={result.collect_ms:.1f} ms, cleanup={result.cleanup_ms:.1f} ms"
    )


def identity_and_png(executor, image_id) -> str:
    env_result = _environment(executor, image_id)
    env = env_result.outputs["result.json"].json_value
    _check((env["uid"], env["euid"]) == (config.SANDBOX_UID,) * 2, "Unexpected real/effective UID")
    _check((env["gid"], env["egid"]) == (config.SANDBOX_GID,) * 2, "Unexpected real/effective GID")
    _check(env["write_errors"] == dict.fromkeys(("/", "/in", "/job"), errno.EROFS), "Writable root/input/ticket")
    _check(env["input"] == "m1-smoke\n" and env["mpl_writable"], "Input or Matplotlib cache probe failed")
    png = _probe(executor, image_id, "probe_png")
    metadata = png.outputs["result.json"].json_value
    _check(metadata["font_family"] == "WenQuanYi Zen Hei", "Unexpected CJK font")
    _check(not metadata["warnings"], f"Matplotlib warnings: {metadata['warnings']}")
    _check("chart.png" in png.outputs, "Missing validated PNG")
    return f"imports={env['matplotlib_import_ms']:.1f} ms, env ({_timing(env_result)}), PNG ({_timing(png)})"


def network_and_proxy(executor, image_id) -> str:
    result = _environment(executor, image_id)
    env = result.outputs["result.json"].json_value
    errors = env["network_errnos"]
    _check(env["net_interfaces"] == ["lo"], "Unexpected network interfaces")
    _check(errors["1.1.1.1:80"] == config.CONTAINER_ENETUNREACH, "Public IP must be unreachable")
    _check(bool(env["network_errors"]["host.docker.internal:7897"]), "Host proxy probe connected")
    _check(env["proxies"] == dict.fromkeys(config.PROXY_ENV_KEYS, ""), "Proxy variables were not all empty")
    return _timing(result)


def timeout_and_removal(executor, image_id) -> str:
    timeout = 1.0
    result = _probe(executor, image_id, "probe_sleep", expected="TIMEOUT", timeout=timeout, sleep_seconds=30)
    timeout_to_confirmation_ms = result.exec_ms - timeout * 1000 + result.cleanup_ms
    _check(timeout_to_confirmation_ms <= config.TIMEOUT_CLEANUP_SEC * 1000, "Timeout cleanup exceeded 5 s")
    return f"timeout-to-confirmed-removal={timeout_to_confirmation_ms:.1f} ms, {_timing(result)}"


def output_entry_limit(executor, image_id) -> str:
    result = _probe(executor, image_id, "probe_out_count", expected="RESOURCE_LIMIT", hold_seconds=10.0)
    _check("entries" in result.error_hint, f"Unexpected quota reason: {result.error_hint}")
    _check(result.exec_ms < 5000, "Output entry limit did not stop execution within 5 s")
    return _timing(result)


def output_byte_and_file_limits(executor, image_id) -> str:
    total = _probe(executor, image_id, "probe_out_bytes", expected="RESOURCE_LIMIT", hold_seconds=10.0)
    _check("bytes" in total.error_hint, f"Unexpected quota reason: {total.error_hint}")
    _check(total.exec_ms < 5000, "Output byte limit did not stop execution within 5 s")
    per_file = _probe(executor, image_id, "probe_fsize")
    _check(
        per_file.outputs["result.json"].json_value == {"errno": errno.EFBIG, "size": config.FSIZE_LIMIT},
        "The single-file limit did not stop the 9 MiB write at 8 MiB",
    )
    return f"total bytes ({_timing(total)}), fsize ({_timing(per_file)})"


def log_limit(executor, image_id) -> str:
    result = _probe(executor, image_id, "probe_log_flood", expected="RESOURCE_LIMIT")
    _check("stdout and stderr" in result.error_hint, f"Unexpected quota reason: {result.error_hint}")
    _check(result.exec_ms < 5000, "Log limit did not stop execution within 5 s")
    return _timing(result)


def _check_startup_lock(executor) -> None:
    child = subprocess.run(
        [sys.executable, "-c", """
import sys
from pathlib import Path
from agent_app.sandbox.executor import SandboxExecutor, SandboxInfraError

class ForbiddenState:
    def __getattr__(self, name):
        raise AssertionError(f"Competing startup accessed {name}")

with SandboxExecutor(ForbiddenState(), ForbiddenState(), Path(sys.argv[1]),
                     lock_path=Path(sys.argv[2])) as executor:
    try:
        executor.startup_cleanup(run_preflight=False)
    except SandboxInfraError as exc:
        if exc.code == "INFRA_ERROR" and str(exc) == "Sandbox process lock is already held":
            sys.exit(0)
        raise
    raise AssertionError("Competing startup acquired the sandbox lock")
""", str(executor.staging_root), str(executor.lock_path)],
        capture_output=True, text=True, timeout=15,
    )
    _check(child.returncode == 0, f"Competing startup was not blocked by the process lock: {child.stderr}")
    _check(executor.admission_open, "Competing startup closed the active executor")


def _recover_crash_fixtures(restarted, image_id) -> RunResult:
    client, store, staging_root = restarted.client, restarted.store, restarted.staging_root
    running_id, unattached_id, unlabeled_id = (uuid4().hex for _ in range(3))
    containers = []
    stages = []
    recovered = False
    try:
        for run_id, seconds in ((running_id, 60), (unattached_id, 0), (unlabeled_id, 60)):
            stage = Path(tempfile.mkdtemp(dir=staging_root))
            stages.append(stage)
            mounts = {f"/{name}": stage / name for name in ("in", "job", "out")}
            for folder in mounts.values():
                folder.mkdir()
            (mounts["/job"] / "ticket.json").write_text(
                f'{{"mode":"smoke","action":"probe_sleep","sleep_seconds":{seconds}}}', encoding="utf-8",
            )
            labels = {
                config.APP_LABEL_KEY: config.APP_LABEL_VALUE,
                "run_id": run_id, "attempt": "1", "mode": "smoke",
            } if run_id != unlabeled_id else {}
            container = client.containers.create(**container_kwargs(image_id, mounts, labels))
            containers.append(container)
            verify_container_config(container.attrs, image_id, mounts)
            store.create_run(run_id, session_id="smoke", staging_dir=stage)
            if seconds:
                store.attach_container(run_id, container.id, stage)
            container.start()
            if not seconds:
                _check(container.wait(timeout=10)["StatusCode"] == 0, "Stopped-container setup failed")
            container.reload()
            _check(container.attrs["State"]["Running"] == bool(seconds), "Unexpected crash fixture state")
            if run_id == unlabeled_id:
                _check(not container.attrs["Config"]["Labels"], "Expected a container without labels")
        _check(store.get_run(unattached_id)["container_id"] is None, "Expected an unattached run")
        _check(not restarted.admission_open, "Admission opened before cleanup")
        try:
            restarted.run_container({"mode": "smoke", "action": "probe_sleep"}, image_id=image_id)
        except SandboxInfraError as exc:
            _check("closed" in str(exc), f"Unexpected admission error: {exc}")
        else:
            raise AssertionError("Run was admitted before startup cleanup")
        restarted.startup_cleanup(image_id=image_id)
        for container in containers:
            _gone(client, container.id)
        for run_id in (running_id, unattached_id, unlabeled_id):
            row = store.get_run(run_id)
            _check(row["status"] == "INTERRUPTED", f"Unfinished run {run_id} was not interrupted")
            _check(row["staging_dir"] is None, f"Interrupted run {run_id} still has a staging record")
        _check(all(not stage.exists() for stage in stages), "Interrupted run's staging still exists")
        recovered = True
        _check(restarted.admission_open, "Admission did not reopen")
        return _environment(restarted, image_id)
    finally:
        if not recovered:
            for container in containers:
                restarted._cleanup_container(container, terminate=True)
            for stage in stages:
                restarted._remove_staging(stage)


def startup_recovery(executor, image_id) -> str:
    _check_startup_lock(executor)
    executor.close()
    with SandboxExecutor(
        executor.client, executor.store, executor.staging_root, lock_path=executor.lock_path,
    ) as restarted:
        result = _recover_crash_fixtures(restarted, image_id)
    executor.startup_cleanup(image_id=image_id)
    return _timing(result)


def collector_rejections(executor, image_id) -> str:
    link = _probe(executor, image_id, "probe_symlink", expected="POLICY_DENIED")
    extra = _probe(executor, image_id, "probe_extra_file", expected="POLICY_DENIED")
    _check("result.json" in link.error_hint and "extra.txt" in extra.error_hint, "Unexpected rejection details")
    _check(not link.outputs and not extra.outputs, "Rejected outputs were returned")
    return f"symlink ({_timing(link)}), extra file ({_timing(extra)})"


SMOKE_GATES = {
    "identity-and-offline-cjk-png": identity_and_png,
    "network-and-proxy": network_and_proxy,
    "timeout-and-removal": timeout_and_removal,
    "output-entry-limit": output_entry_limit,
    "output-byte-and-file-limits": output_byte_and_file_limits,
    "log-limit": log_limit,
    "startup-recovery": startup_recovery,
    "collector-rejections": collector_rejections,
}
