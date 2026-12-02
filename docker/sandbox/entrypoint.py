"""Fixed entrypoint and smoke probes for the Local MVP sandbox."""

import time

PROCESS_STARTED = time.monotonic()

import builtins
import csv
import errno
import json
import math
import os
import re
import shutil
import socket
import sys
import warnings
from contextlib import closing
from decimal import InvalidOperation
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from runtime_core import PROXY_ENV_KEYS
from runtime_core.dsl_engine import (
    DslExecutionError, DslInputError, DslLimitError, execute_dsl_job,
)
from runtime_core.profile import (
    SUPPORTED_PARSER_PROFILES,
    ProfileInputError,
    ProfileLimitError,
    canonical_disclosure_value,
    profile_dataset_path,
)
from runtime_core.tabular import (
    MAX_ROWS,
    XLSX_PARSER_PROFILES,
    TabularInputError,
    TabularLimitError,
    iter_tabular_rows,
    preview_tabular_path,
    result_key,
    source_column,
    source_key,
    source_value,
)

IMPORT_DONE = time.monotonic()
MATPLOTLIB_IMPORT_SEC = 0.0


IN_DIR = Path("/in")
JOB_DIR = Path("/job")
OUT_DIR = Path("/out")
MPL_CACHE = Path("/tmp/mpl")
CJK_FONT = "WenQuanYi Zen Hei"
MIB = 1024**2
_RESOURCE_ERRNOS = {
    code
    for name in ("EFBIG", "ENOSPC", "EMFILE", "ENFILE", "ENOMEM", "EDQUOT")
    if (code := getattr(errno, name, None)) is not None
}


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


def render_bar_chart(plot_data: dict, path: Path) -> None:
    with warnings.catch_warnings(record=True) as plot_warnings:
        warnings.simplefilter("always")
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.font_manager import findfont

        findfont(CJK_FONT, fallback_to_default=False)
        x, y = plot_data["x"], plot_data["y"]
        points = plot_data["points"]
        positions = range(len(points))
        stride = max(1, math.ceil(len(points) / 25))
        ticks = positions[::stride]
        with matplotlib.rc_context({"font.family": CJK_FONT, "text.usetex": False, "text.parse_math": False}):
            figure = Figure(figsize=(8, 4.5), dpi=120, layout="constrained")
            canvas = FigureCanvasAgg(figure)
            axes = figure.subplots()
            axes.bar(positions, [float(point[y]) for point in points])
            axes.set_xticks(ticks, [str(points[index][x]) for index in ticks], rotation=30 if len(ticks) > 8 else 0)
            axes.set(xlabel=x, ylabel=y)
            canvas.print_png(path)
    if plot_warnings:
        raise DslExecutionError("Bar chart renderer emitted warnings")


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


def prepare_matplotlib(*, measure_imports=True):
    global MATPLOTLIB_IMPORT_SEC
    if not MPL_CACHE.exists():
        shutil.copytree("/opt/mpl-cache", MPL_CACHE)
    os.environ["MPLCONFIGDIR"] = str(MPL_CACHE)
    os.environ["HOME"] = "/tmp"
    if measure_imports:
        started = time.monotonic()
        for name in ("matplotlib.backends.backend_agg", "matplotlib.figure", "matplotlib.font_manager"):
            import_module(name)
        MATPLOTLIB_IMPORT_SEC += time.monotonic() - started


def emit_import_metric():
    import_ms = (IMPORT_DONE - PROCESS_STARTED + MATPLOTLIB_IMPORT_SEC) * 1000
    print(f"SANDBOX_METRIC:python_import_ms={import_ms:.3f}", file=sys.stderr)


def python_error(code, status, message):
    print(f"PYTHON_ERROR:{code}:{message}", file=sys.stderr)
    raise SystemExit(status) from None


def python_run(ticket):
    csv.field_size_limit(64 * MIB)
    candidate_path = IN_DIR / "candidate.py"
    candidate_source = ""
    try:
        raw = candidate_path.read_bytes()
        if sha256(raw).hexdigest() != ticket["code_sha256"]:
            python_error("POLICY_DENIED", 2, "Candidate hash mismatch")
        candidate_source = raw.decode("utf-8")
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
        # Exception arguments can contain source cell values. Only expose mapping
        # keys that also appear in the candidate source.
        if isinstance(exc, (SyntaxError, NameError)):
            code, status, message = "SYNTAX_ERROR", 2, "Invalid syntax or unresolved name"
        elif isinstance(exc, KeyError):
            missing_key = exc.args[0] if len(exc.args) == 1 else None
            if (
                isinstance(missing_key, str)
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}", missing_key)
                and missing_key in candidate_source
            ):
                key_label = missing_key
            else:
                key_tag = sha256(
                    f"{type(missing_key).__name__}:{missing_key!r}".encode("utf-8", errors="replace")
                ).hexdigest()[:12]
                key_label = f"key#{key_tag}"
            code, status, message = "COLUMN_MISMATCH", 2, f"Required mapping key {key_label} is missing"
        elif isinstance(exc, MemoryError) or (isinstance(exc, OSError) and exc.errno in _RESOURCE_ERRNOS):
            code, status, message = "RESOURCE_LIMIT", 3, "Candidate exceeded a sandbox resource limit"
        elif isinstance(exc, FileNotFoundError):
            code, status, message = "MISSING_OUTPUT", 5, "Required file is missing"
        else:
            code, status, message = "TYPE_ERROR", 2, "Candidate operation failed"
        exception_type = type(exc).__name__
        if getattr(builtins, exception_type, None) is not type(exc):
            exception_type = "Exception"
        python_error(code, status, f"{exception_type}: {message}")
    if not (OUT_DIR / "result.json").exists():
        python_error("MISSING_OUTPUT", 5, "Candidate did not write result.json")


def _match_source_keys(rows, indices, key_types, targets):
    pending = {}
    for index, target in enumerate(targets):
        key = tuple(result_key(value, kind) for value, kind in zip(json.loads(target), key_types))
        pending.setdefault(key, []).append(index)
    for _, cells in rows:
        if pending:
            try:
                key = tuple(
                    source_key(source_value(cells, column), kind)
                    for column, kind in zip(indices, key_types)
                )
            except (InvalidOperation, ValueError, RecursionError):
                continue
            yield from pending.pop(key, ())


def _match_disclosures(rows, indices, fields, entries):
    date_fields = {"period_end", "published_at"}
    pending = {}
    for index, entry in enumerate(entries):
        values = tuple(canonical_disclosure_value(entry[name]) if name in date_fields else entry[name] for name in fields)
        if None not in values:
            pending.setdefault(entry["source_row_index"], []).append((index, values))
    for row_index, cells in rows:
        expected = pending.get(row_index)
        if expected:
            observed = tuple(
                canonical_disclosure_value(value) if name in date_fields else value
                for name, value in zip(fields, (source_value(cells, column) for column in indices))
            )
            yield from (index for index, values in expected if values == observed)


def _bounded_audit_rows(source):
    for index, cells in enumerate(source, 1):
        if index > MAX_ROWS:
            raise TabularLimitError("Source audit row limit exceeded")
        yield index, cells


def audit_source(ticket):
    csv.field_size_limit(64 * MIB)
    try:
        parser_profile_id = ticket.get("parser_profile_id")
        if not isinstance(parser_profile_id, str) or parser_profile_id not in SUPPORTED_PARSER_PROFILES:
            raise TabularInputError("Unsupported parser profile")
        input_name = "dataset.xlsx" if parser_profile_id in XLSX_PARSER_PROFILES else "dataset.csv"
        header_row = ticket.get("header_row", 1)
        source_options = {"header_row": header_row} if type(header_row) is not int or header_row != 1 else {}
        action = ticket["action"]
        if action == "row_keys":
            fields = [spec["source_field"] for spec in ticket["key_specs"]]
        elif action == "disclosures":
            required = ["company_id", "period_end", "published_at"]
            fields = ticket.get("fields", required)
            if (
                not isinstance(fields, list)
                or any(not isinstance(field, str) or not field.strip() for field in fields)
                or not set(required).issubset(fields)
            ):
                raise TabularInputError("Invalid Excel disclosure audit fields")
        else:
            raise TabularInputError("Unsupported Excel audit action")
        with closing(iter_tabular_rows(
            IN_DIR / input_name, parser_profile_id=parser_profile_id, sheet=ticket.get("sheet"),
            **source_options,
        )) as source:
            header = next(source)
            indices = [source_column(header, name) for name in fields]
            header_matched = None not in indices
            rows = _bounded_audit_rows(source)
            if not header_matched:
                for _ in rows:
                    pass
                matched = []
            elif action == "row_keys":
                key_types = [spec["type"] for spec in ticket["key_specs"]]
                matched = sorted(_match_source_keys(rows, indices, key_types, ticket["targets"]))
            else:
                matched = sorted(_match_disclosures(rows, indices, fields, ticket["pending"]))
        write_result({"header_matched": header_matched, "matched_indices": matched})
    except TabularInputError:
        print("AUDIT_ERROR:INPUT_INVALID:Could not parse the frozen audit dataset", file=sys.stderr)
        raise SystemExit(4) from None
    except TabularLimitError:
        print("AUDIT_ERROR:RESOURCE_LIMIT:The audit dataset exceeds parser limits", file=sys.stderr)
        raise SystemExit(3) from None


def _run_ticket(ticket, mode):
    if mode == "preview":
        csv.field_size_limit(64 * MIB)
        try:
            parser_profile_id = ticket.get("parser_profile_id")
            if not isinstance(parser_profile_id, str) or parser_profile_id not in SUPPORTED_PARSER_PROFILES:
                raise TabularInputError("Unsupported parser profile")
            input_name = ticket.get("input_name")
            if input_name not in ("dataset.csv", "dataset.xlsx"):
                raise TabularInputError("Unsupported input filename")
            write_result(preview_tabular_path(
                IN_DIR / input_name,
                parser_profile_id=parser_profile_id,
                sheet=ticket.get("sheet"),
                max_rows=ticket.get("max_rows", 15),
            ))
        except (TabularInputError, TabularLimitError) as exc:
            code, status = (
                ("INPUT_INVALID", 2) if isinstance(exc, TabularInputError)
                else ("RESOURCE_LIMIT", 3)
            )
            message = " ".join(str(exc).splitlines())[:512]
            print(f"PREVIEW_ERROR:{code}:{message}", file=sys.stderr)
            raise SystemExit(status) from None
        return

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
                header_row=ticket.get("header_row", 1),
                text_columns=ticket.get("text_columns", ()),
                published_at_column=ticket.get("published_at_column"),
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

    if mode == "audit_source":
        audit_source(ticket)
    elif mode == "render_chart":
        prepare_matplotlib()
        render_bar_chart(ticket["plot_data"], OUT_DIR / "chart.png")
    elif mode == "smoke":
        prepare_matplotlib(measure_imports=False)
        SMOKE_ACTIONS[ticket["action"]](ticket)
        return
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
            execute_dsl_job(ticket, IN_DIR, OUT_DIR, render_chart=render_bar_chart)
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


def main():
    ticket = json.loads((JOB_DIR / "ticket.json").read_text(encoding="utf-8"))
    mode = ticket["mode"]
    try:
        _run_ticket(ticket, mode)
    finally:
        if mode in ("preview", "profile", "dsl_run", "python_run", "audit_source", "render_chart"):
            emit_import_metric()


if __name__ == "__main__":
    main()
