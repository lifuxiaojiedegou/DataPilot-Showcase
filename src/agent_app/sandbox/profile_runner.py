"""Run PROFILE on authorized snapshots and reuse validated profiles."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from types import EllipsisType
from uuid import uuid4

from pydantic import ValidationError

from agent_app import config
from agent_app.runtime_core.profile import (
    ProfileInputError, profile_cache_version, validate_published_at_column_override,
)
from agent_app.runtime_core.tabular import XLSX_PARSER_PROFILES
from agent_app.sandbox.executor import RunResult, SandboxExecutor, SandboxInfraError, SandboxRunnerError
from agent_app.schemas import Column, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord, load_authorized_dataset_bytes, validate_parser_options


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


@dataclass(frozen=True)
class PreviewRunResult:
    preview: dict
    run_id: str | None = None
    container_triggered: bool = False
    elapsed_ms: float = 0.0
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


class PreviewExecutionError(SandboxRunnerError):
    pass


def _import_failure(
    store: RunStore, result: RunResult, error_type: type[SandboxRunnerError], code: str, hint: str,
    *, record: bool = True,
) -> SandboxRunnerError:
    if record and result.run_id:
        row = store.get_run(result.run_id)
        if row is not None and row["finished_at_utc"] is not None:
            store.update_run_outcome(result.run_id, "FAILED", code, hint)
    return error_type(
        code, hint, container_triggered=result.container_triggered or result.container_id is not None,
        **result.telemetry(),
    )


def _check_import_result(
    store: RunStore, result: RunResult, operation: str, error_type: type[SandboxRunnerError],
) -> None:
    if result.error_code is None and result.exit_code == 0:
        return
    code = result.error_code or "INFRA_ERROR"
    if result.error_code in (None, "EXEC_ERROR"):
        code = {2: "INPUT_INVALID", 3: "RESOURCE_LIMIT"}.get(result.exit_code, code)
    hint = result.error_hint
    if code in ("INPUT_INVALID", "RESOURCE_LIMIT"):
        prefix = f"{operation}_ERROR:{code}:".encode()
        for line in reversed(result.stderr.splitlines()):
            if line.startswith(prefix):
                message = line[len(prefix):].strip()
                if message:
                    hint = message[:512].decode("utf-8", errors="replace")
                break
    should_record = code in ("INPUT_INVALID", "RESOURCE_LIMIT") and (
        code != result.error_code or hint != result.error_hint
    )
    raise _import_failure(
        store, result, error_type, code, hint or f"{operation} container failed", record=should_record,
    )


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
    candidate: DatasetRecord | None = None,
) -> ProfileRunResult:
    started = monotonic()
    record, raw_bytes = load_authorized_dataset_bytes(
        store, session_id=session_id, dataset_id=dataset_id,
        version=candidate.version if candidate is not None else dataset_version,
        inputs_root=inputs_root,
    )
    if candidate is not None:
        if (record.dataset_id, record.sha256) != (candidate.dataset_id, candidate.sha256):
            raise ProfileExecutionError("INPUT_INVALID", "Dataset changed while validating import options")
        record = candidate
    cache_key = dict(
        sheet=record.sheet, parser_profile_id=record.parser_profile_id,
        profile_version=profile_cache_version(record.header_row, record.text_columns),
    )
    cached = store.get_cached_profile(record.sha256, **cache_key) if candidate is None else None
    if cached is not None:
        try:
            profile = ProfileOut.model_validate_json(cached)
        except ValidationError as exc:
            raise ProfileExecutionError("SCHEMA_INVALID", "Cached profile failed validation") from exc
        try:
            validate_published_at_column_override(
                record.published_at_column, [column.model_dump() for column in profile.columns], record.text_columns,
            )
        except ProfileInputError as exc:
            raise ProfileExecutionError("INPUT_INVALID", str(exc)) from exc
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
                "header_row": record.header_row,
                "text_columns": list(record.text_columns),
                **({"published_at_column": record.published_at_column} if record.published_at_column is not None else {}),
            },
            image_id=image_id,
            inputs={input_name: raw_bytes},
            session_id=session_id,
            dataset_id=record.dataset_id if candidate is None else None,
            dataset_version=record.version if candidate is None else None,
            timeout=timeout,
            deadline_monotonic=deadline_monotonic,
        )
    except SandboxInfraError as exc:
        raise ProfileExecutionError(exc.code, str(exc), container_triggered=exc.container_triggered) from exc

    _check_import_result(store, result, "PROFILE", ProfileExecutionError)
    output = result.outputs.get("result.json")
    if output is None:
        raise _import_failure(
            store, result, ProfileExecutionError, "MISSING_OUTPUT", "PROFILE did not produce result.json",
        )
    try:
        profile = ProfileOut.model_validate(output.json_value)
    except ValidationError as exc:
        raise _import_failure(
            store, result, ProfileExecutionError, "SCHEMA_INVALID", "PROFILE output failed validation",
        ) from exc
    if profile.dataset_id != record.dataset_id:
        raise _import_failure(
            store, result, ProfileExecutionError, "SCHEMA_INVALID", "PROFILE dataset ID does not match the snapshot",
        )
    try:
        validate_published_at_column_override(
            record.published_at_column, [column.model_dump() for column in profile.columns], record.text_columns,
        )
    except ProfileInputError as exc:
        raise _import_failure(store, result, ProfileExecutionError, "INPUT_INVALID", str(exc)) from exc
    if candidate is None:
        store.put_cached_profile(record.sha256, profile.model_dump_json(), **cache_key)
    return ProfileRunResult(
        profile, False, result.run_id, result.container_triggered or result.container_id is not None,
        (monotonic() - started) * 1000, **result.telemetry(),
    )


def run_preview_dataset(
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    *,
    session_id: str,
    dataset_id: str,
    dataset_version: int | None = None,
    parser_profile_id: str | None = None,
    sheet: str | None | EllipsisType = ...,
    max_rows: int = 15,
    inputs_root: Path | None = None,
    timeout: float = config.TIMEOUT_PROFILE_SEC,
) -> PreviewRunResult:
    started = monotonic()
    record, raw_bytes = load_authorized_dataset_bytes(
        store, session_id=session_id, dataset_id=dataset_id, version=dataset_version,
        inputs_root=inputs_root,
    )
    effective_sheet = record.sheet if sheet is ... else sheet
    effective_profile = validate_parser_options(
        record.stored_path.suffix.lower(),
        record.parser_profile_id if parser_profile_id is None else parser_profile_id,
        effective_sheet,
    )
    input_name = "dataset.xlsx" if effective_profile in XLSX_PARSER_PROFILES else "dataset.csv"
    try:
        result = executor.run_container(
            {
                "mode": "preview",
                "input_name": input_name,
                "parser_profile_id": effective_profile,
                "sheet": effective_sheet,
                "max_rows": max_rows,
            },
            image_id=image_id, inputs={input_name: raw_bytes}, session_id=session_id,
            dataset_id=record.dataset_id, dataset_version=record.version, timeout=timeout,
        )
    except SandboxInfraError as exc:
        raise PreviewExecutionError(exc.code, str(exc), container_triggered=exc.container_triggered) from exc

    _check_import_result(store, result, "PREVIEW", PreviewExecutionError)
    output = result.outputs.get("result.json")
    if output is None:
        raise _import_failure(
            store, result, PreviewExecutionError, "MISSING_OUTPUT", "PREVIEW did not produce result.json",
        )
    if not isinstance(output.json_value, dict):
        raise _import_failure(
            store, result, PreviewExecutionError, "SCHEMA_INVALID", "PREVIEW output failed validation",
        )
    return PreviewRunResult(
        output.json_value, result.run_id, result.container_triggered or result.container_id is not None,
        (monotonic() - started) * 1000, **result.telemetry(),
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
