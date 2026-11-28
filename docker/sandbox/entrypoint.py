"""Fixed entrypoint and smoke probes for the Local MVP sandbox."""

import json
import os
import shutil
import socket
import sys
import time
import warnings
from pathlib import Path

from runtime_core import PROXY_ENV_KEYS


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


def main():
    if not MPL_CACHE.exists():
        shutil.copytree("/opt/mpl-cache", MPL_CACHE)
    os.environ["MPLCONFIGDIR"] = str(MPL_CACHE)
    os.environ["HOME"] = "/tmp"

    ticket = json.loads((JOB_DIR / "ticket.json").read_text(encoding="utf-8"))
    mode = ticket["mode"]
    if mode == "smoke":
        SMOKE_ACTIONS[ticket["action"]](ticket)
    elif mode in {"profile", "dsl_run"}:
        raise NotImplementedError(mode)
    else:
        raise ValueError(f"Unknown ticket mode: {mode}")


if __name__ == "__main__":
    main()
