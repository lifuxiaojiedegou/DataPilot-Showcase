"""Single-run Docker execution and startup recovery."""

import errno
import json
import math
import ntpath
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from queue import Empty, Queue
from typing import TypedDict
from uuid import uuid4

from docker.errors import APIError, NotFound
from requests.exceptions import ConnectionError as RequestsConnectionError, ReadTimeout
from urllib3.exceptions import ReadTimeoutError

from agent_app import config
from agent_app.storage.db import RunStore

from .collector import (
    CollectedOutput,
    InvalidOutputFormat,
    OutQuotaExceeded,
    OutputRejected,
    UnsafeOutputEntry,
    collect_outputs,
    is_link_or_reparse,
    scan_out_dir_limits,
)
from .lock import SandboxProcessLock
from .policy import PolicyDenied, container_kwargs, verify_container_config


PUBLICATION_REVOCATION_MARKER = ".revoked"
PUBLICATION_REVOCATION_PREFIX = ".revoke-"


def write_publication_revocation_marker(marker: Path, run_id: str, published_dir: Path) -> bool:
    try:
        with marker.open("x", encoding="utf-8") as stream:
            json.dump({"run_id": run_id, "published_dir": str(published_dir)}, stream)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        try:
            metadata = marker.lstat()
        except OSError:
            return False
        return stat.S_ISREG(metadata.st_mode) and not is_link_or_reparse(metadata)
    except OSError:
        return False
    return True


class SandboxInfraError(RuntimeError):
    def __init__(self, code: str, hint: str, *, container_triggered: bool = False):
        super().__init__(hint)
        self.code = code
        self.container_triggered = container_triggered


def _elapsed_ms(start: float) -> float:
    return (time.monotonic() - start) * 1000


def _is_reserved_windows_name(name: str) -> bool:
    if hasattr(os.path, "isreserved"):
        return os.path.isreserved(name)
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(name)
    return PureWindowsPath(name).is_reserved()


def _remove_directory_tree(path: Path) -> None:
    def retry_readonly(func, entry, exc):
        if not isinstance(exc, PermissionError):
            raise exc
        info = Path(entry).lstat()
        if is_link_or_reparse(info):
            raise exc
        mode = stat.S_IWRITE | stat.S_IREAD
        if stat.S_ISDIR(info.st_mode):
            mode |= stat.S_IEXEC
        os.chmod(entry, mode)
        func(entry)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry_readonly)
    else:
        shutil.rmtree(path, onerror=lambda func, entry, info: retry_readonly(func, entry, info[1]))


def _is_wait_timeout(exc: BaseException) -> bool:
    seen: set[int] = set()
    stack: list[object] = [exc]
    while stack:
        current = stack.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, (ReadTimeout, ReadTimeoutError, TimeoutError)):
            return True
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
        stack.extend(arg for arg in current.args if isinstance(arg, BaseException))
    return False


class ContainerTelemetry(TypedDict, total=False):
    container_id: str | None
    exit_code: int | None
    oom: bool
    timeout: bool
    cleanup_confirmed: bool
    log_truncated: bool
    python_import_ms: float | None
    container_start_ms: float | None
    exec_ms: float | None
    collect_ms: float | None
    cleanup_ms: float | None


@dataclass
class RunResult:
    run_id: str
    image_digest: str
    container_id: str | None = None
    staging_dir: Path | None = None
    error_code: str | None = None
    error_hint: str | None = None
    exit_code: int | None = None
    outputs: dict[str, CollectedOutput] = field(default_factory=dict)
    stdout: bytes = b""
    stderr: bytes = b""
    container_start_ms: float = 0.0
    exec_ms: float = 0.0
    collect_ms: float = 0.0
    cleanup_ms: float = 0.0
    oom: bool = False
    container_triggered: bool = False
    timeout: bool = False
    cleanup_confirmed: bool = False
    log_truncated: bool = False
    python_import_ms: float | None = None

    def telemetry(self) -> ContainerTelemetry:
        return {
            "container_id": self.container_id,
            "exit_code": self.exit_code,
            "oom": self.oom,
            "timeout": self.timeout,
            "cleanup_confirmed": self.cleanup_confirmed,
            "log_truncated": self.log_truncated,
            "python_import_ms": self.python_import_ms,
            "container_start_ms": self.container_start_ms,
            "exec_ms": self.exec_ms,
            "collect_ms": self.collect_ms,
            "cleanup_ms": self.cleanup_ms,
        }


class SandboxRunnerError(RuntimeError):
    def __init__(
        self,
        code: str,
        hint: str,
        *,
        container_triggered: bool = False,
        container_id: str | None = None,
        exit_code: int | None = None,
        oom: bool = False,
        timeout: bool = False,
        cleanup_confirmed: bool = False,
        log_truncated: bool = False,
        python_import_ms: float | None = None,
        container_start_ms: float | None = None,
        exec_ms: float | None = None,
        collect_ms: float | None = None,
        cleanup_ms: float | None = None,
    ) -> None:
        super().__init__(hint)
        self.code = code
        self.hint = hint
        self.container_triggered = container_triggered
        self.container_id = container_id
        self.exit_code = exit_code
        self.oom = oom
        self.timeout = timeout
        self.cleanup_confirmed = cleanup_confirmed
        self.log_truncated = log_truncated
        self.python_import_ms = python_import_ms
        self.container_start_ms = container_start_ms
        self.exec_ms = exec_ms
        self.collect_ms = collect_ms
        self.cleanup_ms = cleanup_ms


class _LogReader:
    def __init__(self, container):
        self._parts = [(bytearray(), bytearray()) for _ in range(2)]
        self._lock = threading.Lock()
        self.exceeded = threading.Event()
        self.truncated = False
        self.done = threading.Event()
        self.error: Exception | None = None
        threading.Thread(target=self._read, args=(container,), daemon=True).start()

    def _read(self, container) -> None:
        half = config.LOG_STREAM_HEAD_TAIL_BYTES // 2
        total = 0
        stream = None
        try:
            stream = container.attach(stdout=True, stderr=True, stream=True, logs=True, demux=True)
            for frame in stream:
                with self._lock:
                    for chunk, (head, tail) in zip(frame, self._parts):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if len(head) + len(tail) + len(chunk) > 2 * half:
                            self.truncated = True
                        split = min(half - len(head), len(chunk))
                        head.extend(chunk[:split])
                        if len(chunk) - split >= half:
                            tail[:] = chunk[-half:]
                        else:
                            tail.extend(chunk[split:])
                            del tail[:max(0, len(tail) - half)]
                if total > config.LOG_TOTAL_MAX_BYTES:
                    self.truncated = True
                    self.exceeded.set()
                    break
        except Exception as exc:
            self.error = exc
        finally:
            try:
                if stream is not None:
                    with suppress(OSError):
                        stream.close()
            finally:
                self.done.set()

    def snapshot(self) -> tuple[bytes, bytes]:
        with self._lock:
            stdout, stderr = (bytes(head + tail) for head, tail in self._parts)
        return stdout, stderr


def _python_import_ms(stderr: bytes) -> float | None:
    prefix = b"SANDBOX_METRIC:python_import_ms="
    for line in reversed(stderr.splitlines()):
        if line.startswith(prefix):
            try:
                value = float(line[len(prefix):])
            except ValueError:
                continue
            if math.isfinite(value) and value >= 0:
                return value
    return None


class SandboxExecutor:
    def __init__(self, client, store: RunStore, staging_root: Path, *, lock_path: Path | None = None):
        self.client = client
        self.store = store
        self.staging_root = Path(staging_root).absolute()
        self.lock_path = Path(config.SANDBOX_LOCK_PATH if lock_path is None else lock_path).absolute()
        self.admission_open = False
        self._slot = threading.Lock()
        self._process_lock = SandboxProcessLock(self.lock_path)

    def __enter__(self) -> "SandboxExecutor":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        with self._slot:
            self.admission_open = False
            self._process_lock.close()

    def _remove_confirmed(self, container, *, terminate: bool) -> None:
        try:
            if terminate:
                with suppress(APIError):
                    container.kill()
        finally:
            self._force_remove_confirmed(container)

    def _force_remove_confirmed(self, container) -> None:
        try:
            container.remove(force=True)
        except NotFound:
            pass
        try:
            self.client.containers.get(container.id)
        except NotFound:
            return
        raise RuntimeError(f"Container {container.id} still exists after removal")

    def _cleanup_container(self, container, *, terminate: bool) -> None:
        # SDK calls can block on the daemon. Bound the whole confirmation sequence.
        outcome: Queue[Exception | None] = Queue(maxsize=1)

        def cleanup() -> None:
            try:
                self._remove_confirmed(container, terminate=terminate)
            except Exception as exc:
                outcome.put(exc)
            else:
                outcome.put(None)

        threading.Thread(target=cleanup, daemon=True).start()
        try:
            error = outcome.get(timeout=config.TIMEOUT_CLEANUP_SEC)
        except Empty as exc:
            raise TimeoutError(
                f"Deletion of {container.id} was not confirmed within {config.TIMEOUT_CLEANUP_SEC:g} s"
            ) from exc
        if error is not None:
            raise error

    def _remove_staging(self, path: Path) -> None:
        if path.parent != self.staging_root:
            raise ValueError(f"Staging path is outside the staging root: {path}")
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            return
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or is_link_or_reparse(metadata)
            or path.resolve(strict=True).parent != self.staging_root
        ):
            raise ValueError(f"Unsafe staging directory: {path}")
        _remove_directory_tree(path)

    def _remove_publication(self, path: Path) -> None:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", path.name):
            raise ValueError(f"Unsafe publication directory: {path}")
        try:
            parent = path.parent.resolve(strict=True)
        except FileNotFoundError:
            return

        def remove(directory: Path, *, skip_unsafe: bool = False) -> None:
            try:
                metadata = directory.lstat()
                safe = (
                    stat.S_ISDIR(metadata.st_mode)
                    and not is_link_or_reparse(metadata)
                    and directory.resolve(strict=True) == parent / directory.name
                )
            except FileNotFoundError:
                return
            if safe:
                try:
                    _remove_directory_tree(directory)
                except FileNotFoundError:
                    try:
                        directory.lstat()
                    except FileNotFoundError:
                        return
                    raise
            elif not skip_unsafe:
                raise ValueError(f"Unsafe publication directory: {directory}")

        remove(path)
        try:
            entries = os.scandir(parent)
        except FileNotFoundError:
            return
        with entries:
            for entry in entries:
                if entry.name.startswith(".publish-"):
                    remove(Path(entry.path), skip_unsafe=True)

    def _recover_publications(self) -> None:
        succeeded = self.store.list_succeeded_publications()
        interrupted = self.store.list_interrupted_publications()
        markers: dict[str, set[Path]] = {}
        for marker in self.staging_root.iterdir():
            if marker.name.startswith(PUBLICATION_REVOCATION_PREFIX):
                run_id = marker.name.removeprefix(PUBLICATION_REVOCATION_PREFIX)
                metadata = marker.lstat()
                if (
                    not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", run_id)
                    or not stat.S_ISREG(metadata.st_mode) or is_link_or_reparse(metadata)
                ):
                    raise ValueError(f"Invalid publication revocation marker: {marker}")
                markers.setdefault(run_id, set()).add(marker)
        for row in (*succeeded, *interrupted):
            run_id = row["run_id"]
            marker = Path(row["published_dir"]).parent / f"{PUBLICATION_REVOCATION_PREFIX}{run_id}"
            if marker.is_file():
                markers.setdefault(run_id, set()).add(marker)

        to_revoke = set(markers)
        for row in succeeded:
            run_id = row["run_id"]
            path = Path(row["published_dir"])
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                revoked = True
            else:
                revoked = (
                    stat.S_ISDIR(metadata.st_mode) and not is_link_or_reparse(metadata)
                    and (path / PUBLICATION_REVOCATION_MARKER).exists()
                )
            if revoked:
                to_revoke.add(run_id)
        for run_id in to_revoke:
            row = self.store.get_run(run_id)
            if row is not None and row["status"] == "SUCCEEDED":
                self.store.revoke_run_artifacts(
                    run_id, "INFRA_ERROR", "Recovered failed publication revocation",
                )

        publications = self.store.list_interrupted_publications()
        for row in publications:
            self._remove_publication(Path(row["published_dir"]))
        self.store.clear_interrupted_publications([row["run_id"] for row in publications])
        for run_id, run_markers in markers.items():
            row = self.store.get_run(run_id)
            if row is not None and (row["status"] == "SUCCEEDED" or row["published_dir"] is not None):
                raise ValueError(f"Publication revocation is still pending for {run_id}")
            for marker in run_markers:
                marker.unlink(missing_ok=True)

    def startup_cleanup(self, *, image_id: str | None = None, run_preflight: bool = True) -> None:
        if not self._slot.acquire(blocking=False):
            raise SandboxInfraError("INFRA_ERROR", "Sandbox slot is busy")
        try:
            if self.admission_open:
                return
            try:
                self._process_lock.acquire()
            except BlockingIOError as exc:
                raise SandboxInfraError("INFRA_ERROR", "Sandbox process lock is already held") from exc
            self.staging_root.mkdir(parents=True, exist_ok=True)
            if self.staging_root.resolve(strict=True) != self.staging_root:
                raise ValueError("Staging root must be a physical directory")
            if is_link_or_reparse(self.staging_root.lstat()):
                raise ValueError("Staging root is a reparse point")
            self.store.init_db()
            unfinished = self.store.list_unfinished_runs()
            labeled = self.client.containers.list(
                all=True, filters={"label": f"{config.APP_LABEL_KEY}={config.APP_LABEL_VALUE}"}
            )
            containers = {container.id: container for container in labeled}
            for row in unfinished:
                cid = row["container_id"]
                if cid and cid not in containers:
                    try:
                        containers[cid] = self.client.containers.get(cid)
                    except NotFound:
                        continue
            for container in containers.values():
                self._cleanup_container(container, terminate=True)
            self.store.mark_runs_interrupted([row["run_id"] for row in unfinished])
            self.store.recover_orphaned_model_reservations()
            self._recover_publications()
            # Keep paths pending until deletion succeeds, including across a restart.
            staging = self.store.list_finished_staging()
            for row in staging:
                self._remove_staging(Path(row["staging_dir"]))
            for path in self.staging_root.iterdir():
                metadata = path.lstat()
                if stat.S_ISDIR(metadata.st_mode) or is_link_or_reparse(metadata):
                    self._remove_staging(path)
            self.store.clear_finished_staging([row["run_id"] for row in staging])
            if run_preflight:
                if not image_id:
                    raise SandboxInfraError("INFRA_ERROR", "Sandbox startup preflight requires an image ID")
                self._preflight(image_id)
            self.admission_open = True
        except SandboxInfraError:
            raise
        except Exception as exc:
            raise SandboxInfraError("INFRA_ERROR", f"Startup cleanup failed: {exc}") from exc
        finally:
            try:
                if not self.admission_open:
                    self._process_lock.close()
            finally:
                self._slot.release()

    def _preflight(self, image_id: str) -> None:
        probe = "m1-smoke\n"
        result = self._run(
            {"mode": "smoke", "action": "probe_env"}, image_id, {"probe.txt": probe.encode()},
            "smoke", None, None, 1, None, None,
        )
        if result.error_code is not None or result.exit_code != 0:
            raise SandboxInfraError(
                "INFRA_ERROR", f"Sandbox startup preflight failed: {result.error_hint or result.error_code}",
                container_triggered=result.container_triggered,
            )
        report = result.outputs.get("result.json")
        env = report.json_value if report is not None else None
        if not isinstance(env, dict):
            raise SandboxInfraError(
                "INFRA_ERROR", "Sandbox startup preflight did not return an environment report",
                container_triggered=result.container_triggered,
            )
        expected = {
            "uid": config.SANDBOX_UID,
            "euid": config.SANDBOX_UID,
            "gid": config.SANDBOX_GID,
            "egid": config.SANDBOX_GID,
            "write_errors": dict.fromkeys(("/", "/in", "/job"), errno.EROFS),
            "input": probe,
            "net_interfaces": ["lo"],
            "proxies": dict.fromkeys(config.PROXY_ENV_KEYS, ""),
        }
        mismatches = [name for name, value in expected.items() if env.get(name) != value]
        network = env.get("network_errnos")
        if not isinstance(network, dict) or network.get("1.1.1.1:80") != config.CONTAINER_ENETUNREACH:
            mismatches.append("network_errnos")
        mismatches.extend(name for name in ("out_writable", "mpl_writable") if env.get(name) is not True)
        if mismatches:
            raise SandboxInfraError(
                "INFRA_ERROR", f"Sandbox startup preflight failed: {', '.join(mismatches)}",
                container_triggered=result.container_triggered,
            )

    def run_container(
        self,
        ticket: dict,
        *,
        image_id: str,
        inputs: dict[str, bytes] | None = None,
        session_id: str = "local",
        dataset_id: str | None = None,
        dataset_version: int | None = None,
        attempt: int = 1,
        timeout: float | None = None,
        deadline_monotonic: float | None = None,
        cancel: threading.Event | None = None,
        finalize_on_success: bool = True,
        run_id: str | None = None,
    ) -> RunResult:
        if run_id is not None and (
            not isinstance(run_id, str) or re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", run_id) is None
        ):
            raise PolicyDenied("A valid run ID is required")
        if not self.admission_open:
            raise SandboxInfraError("INFRA_ERROR", "Sandbox admission is closed")
        if not self._slot.acquire(blocking=False):
            raise SandboxInfraError("INFRA_ERROR", "Sandbox slot is busy")
        try:
            if not self.admission_open:
                raise SandboxInfraError("INFRA_ERROR", "Sandbox admission is closed")
            return self._run(
                ticket, image_id, inputs or {}, session_id, dataset_id, dataset_version,
                attempt, timeout, cancel, finalize_on_success=finalize_on_success, run_id=run_id,
                deadline_monotonic=deadline_monotonic,
            )
        finally:
            self._slot.release()

    def _run(
        self, ticket, image_id, inputs, session_id, dataset_id, dataset_version, attempt, timeout, cancel,
        *, finalize_on_success: bool = True, run_id: str | None = None,
        deadline_monotonic: float | None = None,
    ):
        result = RunResult(run_id=run_id or uuid4().hex, image_digest=image_id)
        mode = ticket.get("mode")
        max_timeout = (
            config.TIMEOUT_PROFILE_SEC if mode in ("profile", "preview", "audit_source") else config.TIMEOUT_EXEC_SEC
        )
        if timeout is not None and timeout < 0:
            raise PolicyDenied("Execution timeout must be non-negative")
        effective_timeout = max_timeout if timeout is None else min(timeout, max_timeout)
        deadline = time.monotonic() + effective_timeout
        if deadline_monotonic is not None:
            deadline = min(deadline, deadline_monotonic)
        container = reader = None
        started = exited = recorded = False
        try:
            if mode not in ("smoke", "profile", "preview", "audit_source", "dsl_run", "python_run", "render_chart"):
                raise PolicyDenied("Unknown ticket mode")
            if mode in ("dsl_run", "python_run"):
                run_id = run_id or ticket.get("run_id", f"run_{result.run_id}")
                if not isinstance(run_id, str) or re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", run_id) is None:
                    name = "DSL" if mode == "dsl_run" else "Python"
                    raise PolicyDenied(f"{name} ticket requires a valid run ID")
                result.run_id = run_id
                ticket = {**ticket, "run_id": run_id}
                if mode == "python_run":
                    ticket["attempt"] = attempt
            stage = result.staging_dir = Path(tempfile.mkdtemp(dir=self.staging_root))
            start_run = self.store.start_run_attempt if mode == "python_run" else self.store.create_run
            start_run(
                result.run_id, session_id=session_id, dataset_id=dataset_id,
                dataset_version=dataset_version, attempt=attempt, staging_dir=stage,
            )
            recorded = True
            mounts = {f"/{name}": stage / name for name in ("in", "job", "out")}
            for directory in mounts.values():
                directory.mkdir()
            if os.name != "nt":
                mounts["/out"].chmod(0o777)
            for name, contents in inputs.items():
                filename = PureWindowsPath(name)
                if (
                    not name or filename.name != name or _is_reserved_windows_name(name)
                    or name.endswith((".", " ")) or ":" in name
                ):
                    raise PolicyDenied(f"Invalid input filename: {name!r}")
                if len(contents) > config.INPUT_MAX_BYTES:
                    raise OutQuotaExceeded("Input file exceeds 64 MiB")
                with (mounts["/in"] / name).open("xb") as stream:
                    stream.write(contents)
            (mounts["/job"] / "ticket.json").write_text(
                json.dumps(ticket, ensure_ascii=False, allow_nan=False), encoding="utf-8"
            )
            labels = {
                config.APP_LABEL_KEY: config.APP_LABEL_VALUE,
                "run_id": result.run_id, "attempt": str(attempt), "mode": mode,
            }
            kwargs = container_kwargs(image_id, mounts, labels)
            if time.monotonic() >= deadline:
                raise SandboxInfraError("TIMEOUT", "Execution deadline exceeded before container creation")
            result.container_triggered = True
            container = self.client.containers.create(**kwargs)
            result.container_id = container.id
            self.store.attach_container(result.run_id, container.id, str(stage))
            verify_container_config(container.attrs, image_id, mounts)
            if time.monotonic() >= deadline:
                raise SandboxInfraError("TIMEOUT", "Execution deadline exceeded before container start")
            started = True
            start = time.monotonic()
            try:
                container.start()
                result.container_start_ms = _elapsed_ms(start)
                reader = _LogReader(container)
                self._wait(container, mounts["/out"], reader, deadline, cancel)
                exited = True
                state = container.attrs["State"]
                result.exit_code = state["ExitCode"]
                result.oom = bool(state.get("OOMKilled"))
                if result.oom:
                    result.error_code = "RESOURCE_LIMIT"
                    result.error_hint = f"Container exited with {result.exit_code}, OOMKilled=True"
                elif result.exit_code:
                    result.error_code = "EXEC_ERROR"
                    result.error_hint = f"Container exited with {result.exit_code}"
            finally:
                result.exec_ms = _elapsed_ms(start)
        except KeyboardInterrupt:
            result.error_code, result.error_hint = "CANCELLED", "Interrupted by keyboard"
            raise
        except (PolicyDenied, UnsafeOutputEntry) as exc:
            result.error_code, result.error_hint = "POLICY_DENIED", str(exc)
        except OutQuotaExceeded as exc:
            result.error_code, result.error_hint = "RESOURCE_LIMIT", str(exc)
        except SandboxInfraError as exc:
            result.error_code, result.error_hint = exc.code, str(exc)
            result.timeout = exc.code == "TIMEOUT"
        except Exception as exc:
            result.error_code, result.error_hint = "INFRA_ERROR", str(exc)
        finally:
            # A create request can reach the daemon even if the client loses the response.
            safe_to_collect = not result.container_triggered or container is not None
            if container is not None:
                cleanup_start = time.monotonic()
                try:
                    self._cleanup_container(container, terminate=started and not exited)
                except Exception as exc:
                    safe_to_collect = False
                    result.error_code, result.error_hint = "INFRA_ERROR", f"Container cleanup failed: {exc}"
                else:
                    result.cleanup_confirmed = True
                finally:
                    result.cleanup_ms = _elapsed_ms(cleanup_start)
            if reader is not None:
                result.stdout, result.stderr = reader.snapshot()
                result.log_truncated = reader.truncated
                result.python_import_ms = _python_import_ms(result.stderr)
            if not safe_to_collect:
                self.admission_open = False
            else:
                self._collect_and_finish(
                    result, recorded, finalize_on_success=finalize_on_success, python_run=mode == "python_run",
                    preview=mode == "preview",
                )
        return result

    def _wait(self, container, out_dir, reader, deadline, cancel) -> None:
        exited = False
        while True:
            if cancel is not None and cancel.is_set():
                raise SandboxInfraError("CANCELLED", "Cancellation requested", container_triggered=True)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SandboxInfraError("TIMEOUT", "Execution deadline exceeded", container_triggered=True)
            logs_done = reader.done.is_set()
            if reader.exceeded.is_set():
                raise OutQuotaExceeded("Combined stdout and stderr exceeded 1 MiB")
            if logs_done and reader.error is not None:
                raise SandboxInfraError(
                    "INFRA_ERROR", f"Docker log stream failed: {reader.error}", container_triggered=True,
                )
            scan_out_dir_limits(out_dir)
            if exited:
                if logs_done:
                    container.reload()
                    scan_out_dir_limits(out_dir)
                    if time.monotonic() >= deadline:
                        raise SandboxInfraError("TIMEOUT", "Execution deadline exceeded", container_triggered=True)
                    return
                reader.done.wait(min(0.25, remaining))
                continue
            try:
                container.wait(timeout=min(0.25, remaining))
                exited = True
            except (ReadTimeout, ReadTimeoutError, TimeoutError, RequestsConnectionError) as exc:
                if _is_wait_timeout(exc):
                    continue
                raise

    def _collect_and_finish(
        self, result: RunResult, recorded: bool, *, finalize_on_success: bool = True, python_run: bool = False,
        preview: bool = False,
    ) -> None:
        try:
            if result.error_code is None and result.exit_code == 0 and result.staging_dir is not None:
                start = time.monotonic()
                try:
                    result.outputs = collect_outputs(
                        result.staging_dir / "out",
                        self.staging_root,
                        deadline=start + config.TIMEOUT_COLLECT_SEC,
                        preview=preview,
                    )
                except OutputRejected as exc:
                    if python_run and isinstance(exc, InvalidOutputFormat):
                        result.error_code = "SCHEMA_INVALID"
                    else:
                        result.error_code = "POLICY_DENIED"
                    result.error_hint = str(exc)
                except TimeoutError as exc:
                    result.error_code, result.error_hint = "TIMEOUT", str(exc)
                    result.timeout = True
                finally:
                    result.collect_ms = _elapsed_ms(start)
        except Exception as exc:
            result.error_code, result.error_hint = "INFRA_ERROR", f"Output collection failed: {exc}"
        try:
            if result.staging_dir is not None:
                self._remove_staging(result.staging_dir)
            if recorded:
                if result.error_code is None and result.exit_code == 0:
                    if not finalize_on_success:
                        return
                    status = "SUCCEEDED"
                else:
                    status = "CANCELLED" if result.error_code == "CANCELLED" else "FAILED"
                if python_run and result.error_code == "POLICY_DENIED":
                    result.error_hint = "Python sandbox policy rejected the run"
                if python_run and result.error_code == "INFRA_ERROR":
                    result.error_hint = "Python sandbox infrastructure failed"
                self.store.finish_run(result.run_id, status, result.error_code, result.error_hint)
        except Exception as exc:
            self.admission_open = False
            result.outputs.clear()
            result.error_code, result.error_hint = "INFRA_ERROR", f"Run finalization failed: {exc}"
