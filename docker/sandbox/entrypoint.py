"""Fixed entrypoint and smoke probes for the Local MVP sandbox."""

import builtins
import csv
import json
import os
import shutil
import socket
import sys
import time
import warnings
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from runtime_core import PROXY_ENV_KEYS
from runtime_core.dsl_engine import DslExecutionError, DslInputError, DslLimitError, execute_dsl_job
from runtime_core.profile import (
    SUPPORTED_PARSER_PROFILES,
    ProfileInputError,
    ProfileLimitError,
    profile_dataset_path,
)


IN_DIR = Path("/in")
JOB_DIR = Path("/job")
OUT_DIR = Path("/out")
MPL_CACHE = Path("/tmp/mpl")
CJK_FONT = "WenQuanYi Zen Hei"
MIB = 1024**2


def write_result(result):
    (OUT_DIR / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def write_error(directory):
    probe = directory / ".sandbox-write-probe"
    try:
        with probe.open("xb") as handle:
            handle.write(b"probe")
    except OSError as exc:
        return exc.errno
    probe.unlink()
    return None


def network_error(host, port):
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return None, None
    except OSError as exc:
        return str(exc), exc.errno


def probe_env(ticket):
    import_started = time.monotonic()
    import matplotlib
    import_ms = (time.monotonic() - import_started) * 1000

    out_probe = OUT_DIR / ".sandbox-write-probe"
    out_probe.write_bytes(b"probe")
    out_writable = out_probe.read_bytes() == b"probe"
    out_probe.unlink()
    network = {
        "1.1.1.1:80": network_error("1.1.1.1", 80),
        "host.docker.internal:7897": network_error("host.docker.internal", 7897),
    }
    write_result({
        "uid": os.getuid(), "gid": os.getgid(),
        "euid": os.geteuid(), "egid": os.getegid(),
        "write_errors": {str(path): write_error(path) for path in (Path("/"), IN_DIR, JOB_DIR)},
        "input": (IN_DIR / "probe.txt").read_text(encoding="utf-8"),
        "out_writable": out_writable,
        "net_interfaces": sorted(os.listdir("/sys/class/net")),
        "network_errors": {endpoint: error for endpoint, (error, _) in network.items()},
        "network_errnos": {endpoint: number for endpoint, (_, number) in network.items()},
        "proxies": {name: os.environ.get(name) for name in PROXY_ENV_KEYS},
        "matplotlib_version": matplotlib.__version__,
        "matplotlib_import_ms": import_ms,
        "mpl_writable": write_error(MPL_CACHE) is None,
    })


def probe_sleep(ticket):
    deadline = time.monotonic() + ticket.get("sleep_seconds", 30)
    remaining = deadline - time.monotonic()
    while remaining > 0:
        time.sleep(min(remaining, 0.1))
        remaining = deadline - time.monotonic()


def probe_out_count(ticket):
    for index in range(ticket.get("file_count", 20)):
        (OUT_DIR / f"probe-{index}.txt").write_bytes(b"probe")
    time.sleep(ticket.get("hold_seconds", 10.0))


def probe_out_bytes(ticket):
    payload = b"\0" * (7 * MIB)
    for index in range(4):
        (OUT_DIR / f"probe-{index}.bin").write_bytes(payload)
    time.sleep(ticket.get("hold_seconds", 10.0))


def probe_log_flood(ticket):
    chunk = b"x" * 1023 + b"\n"
    for _ in range(1536):
        sys.stdout.buffer.write(chunk)
    sys.stdout.buffer.flush()
    time.sleep(10.0)


def probe_fsize(ticket):
    output = OUT_DIR / "big.bin"
    error = None
    try:
        output.write_bytes(b"\0" * (9 * MIB))
    except OSError as exc:
        error = exc.errno

    size = output.stat().st_size
    output.unlink()
    write_result({"errno": error, "size": size})


def probe_symlink(ticket):
    (OUT_DIR / "result.json").symlink_to("/etc/passwd")


def probe_extra_file(ticket):
    write_result({"ok": True})
    (OUT_DIR / "extra.txt").write_bytes(b"extra")


def probe_png(ticket):
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import findfont

    findfont(CJK_FONT, fallback_to_default=False)
    with warnings.catch_warnings(record=True) as plot_warnings:
        warnings.simplefilter("always")
        with matplotlib.rc_context({"font.family": CJK_FONT}):
            figure = Figure(figsize=(5, 3), dpi=100, layout="constrained")
            canvas = FigureCanvasAgg(figure)
            axes = figure.subplots()
            axes.bar(["一月", "二月", "三月"], [5, 8, 6])
            axes.set(title="月度销售额", ylabel="销售额")
            canvas.print_png(OUT_DIR / "chart.png")

    write_result({
        "font_family": CJK_FONT,
        "warnings": [str(warning.message) for warning in plot_warnings],
    })


SMOKE_ACTIONS = {
    "probe_env": probe_env,
    "probe_sleep": probe_sleep,
    "probe_out_count": probe_out_count,
    "probe_out_bytes": probe_out_bytes,
    "probe_log_flood": probe_log_flood,
    "probe_fsize": probe_fsize,
    "probe_symlink": probe_symlink,
    "probe_extra_file": probe_extra_file,
    "probe_png": probe_png,
}


def prepare_matplotlib():
    if not MPL_CACHE.exists():
        shutil.copytree("/opt/mpl-cache", MPL_CACHE)
    os.environ["MPLCONFIGDIR"] = str(MPL_CACHE)
    os.environ["HOME"] = "/tmp"


def python_error(code, status, message):
    print(f"PYTHON_ERROR:{code}:{message}", file=sys.stderr)
    raise SystemExit(status) from None


def python_run(ticket):
    csv.field_size_limit(64 * MIB)
    candidate_path = IN_DIR / "candidate.py"
    try:
        raw = candidate_path.read_bytes()
        if sha256(raw).hexdigest() != ticket["code_sha256"]:
            python_error("POLICY_DENIED", 2, "Candidate hash mismatch")
        raw.decode("utf-8")
        if ticket["intent"]["result"]["kind"] == "chart":
            prepare_matplotlib()

        spec = spec_from_file_location("sandbox_candidate", candidate_path)
        module = module_from_spec(spec)
        context = {
            key: ticket[key]
            for key in ("run_id", "attempt", "datasets", "profiles", "intent", "basis_card")
        }
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            module.run(IN_DIR, OUT_DIR, context)
        finally:
            sys.modules.pop(spec.name, None)
    except Exception as exc:
        # Exception arguments can contain source cell values. Report only the type
        # and a fixed diagnostic for the operation that failed.
        if isinstance(exc, (SyntaxError, NameError)):
            code, status, message = "SYNTAX_ERROR", 2, "Invalid syntax or unresolved name"
        elif isinstance(exc, KeyError):
            code, status, message = "COLUMN_MISMATCH", 2, "Required mapping key is missing"
        elif isinstance(exc, FileNotFoundError):
            code, status, message = "MISSING_OUTPUT", 5, "Required file is missing"
        elif isinstance(exc, MemoryError):
            code, status, message = "RESOURCE_LIMIT", 3, "Candidate exceeded its memory limit"
        else:
            code, status, message = "TYPE_ERROR", 2, "Candidate operation failed"
        exception_type = type(exc).__name__
        if getattr(builtins, exception_type, None) is not type(exc):
            exception_type = "Exception"
        python_error(code, status, f"{exception_type}: {message}")
    if not (OUT_DIR / "result.json").exists():
        python_error("MISSING_OUTPUT", 5, "Candidate did not write result.json")


def main():
    ticket = json.loads((JOB_DIR / "ticket.json").read_text(encoding="utf-8"))
    mode = ticket["mode"]
    if mode == "profile":
        # The one-shot profiler can accept a field up to the host's input byte limit.
        csv.field_size_limit(64 * MIB)
        try:
            parser_profile_id = ticket.get("parser_profile_id")
            if (
                not isinstance(parser_profile_id, str)
                or parser_profile_id not in SUPPORTED_PARSER_PROFILES
            ):
                raise ProfileInputError("Unsupported parser profile")
            input_name = ticket.get("input_name", "dataset.csv")
            if input_name not in ("dataset.csv", "dataset.xlsx"):
                raise ProfileInputError("Unsupported input filename")
            write_result(profile_dataset_path(
                IN_DIR / input_name,
                dataset_id=ticket["dataset_id"],
                profile_id=ticket["profile_id"],
                parser_profile_id=parser_profile_id,
                sheet=ticket.get("sheet"),
            ))
        except (ProfileInputError, ProfileLimitError) as exc:
            code, status = (
                ("INPUT_INVALID", 2) if isinstance(exc, ProfileInputError)
                else ("RESOURCE_LIMIT", 3)
            )
            message = " ".join(str(exc).splitlines())[:512]
            print(f"PROFILE_ERROR:{code}:{message}", file=sys.stderr)
            raise SystemExit(status) from None
        return

    if mode == "smoke":
        prepare_matplotlib()
        SMOKE_ACTIONS[ticket["action"]](ticket)
    elif mode == "dsl_run":
        csv.field_size_limit(64 * MIB)
        try:
            for dataset in ticket["datasets"]:
                parser_profile_id = dataset.get("parser_profile_id")
                if (
                    not isinstance(parser_profile_id, str)
                    or parser_profile_id not in SUPPORTED_PARSER_PROFILES
                ):
                    raise DslExecutionError("Unsupported parser profile")
            if ticket["plan"]["result"]["kind"] == "chart":
                prepare_matplotlib()
            execute_dsl_job(ticket, IN_DIR, OUT_DIR)
        except DslLimitError as exc:
            print(f"DSL_ERROR:RESOURCE_LIMIT:{exc}", file=sys.stderr)
            raise SystemExit(3) from None
        except DslInputError as exc:
            print(f"DSL_ERROR:INPUT_INVALID:{exc}", file=sys.stderr)
            raise SystemExit(4) from None
        except DslExecutionError as exc:
            print(f"DSL_ERROR:EXEC_ERROR:{exc}", file=sys.stderr)
            raise SystemExit(2) from None
    elif mode == "python_run":
        python_run(ticket)
    else:
        raise ValueError(f"Unknown ticket mode: {mode}")


if __name__ == "__main__":
    main()
