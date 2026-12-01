"""Run PROFILE on authorized snapshots and reuse validated profiles."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from uuid import uuid4

from pydantic import ValidationError

from agent_app import config
from agent_app.runtime_core.profile import PROFILE_VERSION
from agent_app.runtime_core.tabular import XLSX_PARSER_PROFILES
from agent_app.sandbox.executor import SandboxExecutor, SandboxInfraError, SandboxRunnerError
from agent_app.schemas import Column, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import load_authorized_dataset_bytes


@dataclass(frozen=True)
class ProfileRunResult:
    profile: ProfileOut
    cache_hit: bool
    run_id: str | None
    container_triggered: bool
    elapsed_ms: float
    container_id: str | None = None
    exit_code: int | None = None
    oom: bool = False
    timeout: bool = False
    cleanup_confirmed: bool = False
    log_truncated: bool = False
    python_import_ms: float | None = None
    container_start_ms: float | None = None
    exec_ms: float | None = None
    collect_ms: float | None = None
    cleanup_ms: float | None = None


class ProfileExecutionError(SandboxRunnerError):
    pass


def run_profile_dataset(
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    *,
    session_id: str,
    dataset_id: str,
    dataset_version: int | None = None,
    inputs_root: Path | None = None,
    timeout: float = config.TIMEOUT_PROFILE_SEC,
    deadline_monotonic: float | None = None,
) -> ProfileRunResult:
    started = monotonic()
    record, raw_bytes = load_authorized_dataset_bytes(
        store, session_id=session_id, dataset_id=dataset_id, version=dataset_version,
        inputs_root=inputs_root,
    )
    cache_key = dict(
        sheet=record.sheet, parser_profile_id=record.parser_profile_id,
        profile_version=PROFILE_VERSION,
    )
    cached = store.get_cached_profile(record.sha256, **cache_key)
    if cached is not None:
        try:
            profile = ProfileOut.model_validate_json(cached)
        except ValidationError as exc:
            raise ProfileExecutionError("SCHEMA_INVALID", "Cached profile failed validation") from exc
        profile = profile.model_copy(update={
            "dataset_id": record.dataset_id,
            "columns": [
                column.model_copy(update={"dataset_id": record.dataset_id})
                for column in profile.columns
            ],
        })
        return ProfileRunResult(profile, True, None, False, (monotonic() - started) * 1000)

    input_name = "dataset.xlsx" if record.parser_profile_id in XLSX_PARSER_PROFILES else "dataset.csv"
    try:
        result = executor.run_container(
            {
                "mode": "profile",
                "dataset_id": record.dataset_id,
                "profile_id": f"prof_{uuid4().hex[:12]}",
                "input_name": input_name,
                "parser_profile_id": record.parser_profile_id,
                "sheet": record.sheet,
            },
            image_id=image_id,
            inputs={input_name: raw_bytes},
            session_id=session_id,
            dataset_id=record.dataset_id,
            dataset_version=record.version,
            timeout=timeout,
            deadline_monotonic=deadline_monotonic,
        )
    except SandboxInfraError as exc:
        raise ProfileExecutionError(exc.code, str(exc), container_triggered=exc.container_triggered) from exc

    container_triggered = result.container_triggered or result.container_id is not None
    telemetry = result.telemetry()

    def record_failure(code: str, hint: str) -> ProfileExecutionError:
        if result.run_id:
            store.update_run_outcome(result.run_id, "FAILED", code, hint)
        return ProfileExecutionError(code, hint, container_triggered=container_triggered, **telemetry)

    if result.error_code is not None or result.exit_code != 0:
        code = result.error_code or "INFRA_ERROR"
        if result.error_code == "EXEC_ERROR":
            code = {2: "INPUT_INVALID", 3: "RESOURCE_LIMIT"}.get(result.exit_code, code)
        hint = result.error_hint
        prefix = f"PROFILE_ERROR:{code}:".encode()
        if code in ("INPUT_INVALID", "RESOURCE_LIMIT"):
            for line in reversed(result.stderr.splitlines()):
                if line.startswith(prefix):
                    message = line[len(prefix):].strip()
                    if message:
                        hint = message[:512].decode("utf-8", errors="replace")
                    break
        if (
            (result.error_code == "EXEC_ERROR" and code != result.error_code)
            or hint != result.error_hint
        ):
            raise record_failure(code, hint or "PROFILE container failed")
        raise ProfileExecutionError(
            code, hint or "PROFILE container failed", container_triggered=container_triggered, **telemetry,
        )

    output = result.outputs.get("result.json")
    if output is None:
        raise record_failure("MISSING_OUTPUT", "PROFILE did not produce result.json")
    try:
        profile = ProfileOut.model_validate(output.json_value)
    except ValidationError as exc:
        raise record_failure("SCHEMA_INVALID", "PROFILE output failed validation") from exc
    if profile.dataset_id != record.dataset_id:
        raise record_failure("SCHEMA_INVALID", "PROFILE dataset ID does not match the snapshot")
    store.put_cached_profile(record.sha256, profile.model_dump_json(), **cache_key)
    return ProfileRunResult(
        profile, False, result.run_id, container_triggered, (monotonic() - started) * 1000, **telemetry,
    )


_QUESTION_TOKEN = re.compile(r"[^\W_]+")


def project_columns_for_plan(
    columns: Sequence[Column], question: str, *, max_columns: int = 24
) -> list[Column]:
    limit = max(0, min(max_columns, 24))
    question = question.casefold()
    tokens = set(_QUESTION_TOKEN.findall(question))

    def mentions(column: Column) -> bool:
        label = column.label.casefold()
        return (
            column.id.casefold() in question
            or bool(label and label in question)
            or not tokens.isdisjoint(_QUESTION_TOKEN.findall(label))
        )

    by_dataset: dict[str, list[Column]] = {}
    for column in columns:
        by_dataset.setdefault(column.dataset_id, []).append(column)
    if len(by_dataset) <= 1:
        return sorted(columns, key=lambda column: not mentions(column))[:limit]

    quotas = dict.fromkeys(by_dataset, 0)
    active = list(by_dataset)
    remaining = limit
    while remaining and active:
        share, extra = divmod(remaining, len(active))
        for index, dataset_id in enumerate(active):
            available = len(by_dataset[dataset_id]) - quotas[dataset_id]
            allocated = min(available, share + (index < extra))
            quotas[dataset_id] += allocated
            remaining -= allocated
        active = [dataset_id for dataset_id in active if quotas[dataset_id] < len(by_dataset[dataset_id])]

    return [
        column
        for dataset_id, dataset_columns in by_dataset.items()
        for column in sorted(dataset_columns, key=lambda column: not mentions(column))[:quotas[dataset_id]]
    ]
