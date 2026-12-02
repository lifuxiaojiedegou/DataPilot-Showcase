"""Execute a validated plan against authorized, immutable dataset snapshots."""

import csv
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO, TextIOWrapper
from itertools import islice
from pathlib import Path
from time import monotonic

from pydantic import ValidationError

from agent_app import config
from agent_app.dsl.validator import PlanValidationError, ValidatedPlan, validate_plan
from agent_app.runtime_core.profile import _HEADER_CONTROLS, profile_cache_version
from agent_app.runtime_core.tabular import SUPPORTED_PARSER_PROFILES, XLSX_PARSER_PROFILES
from agent_app.schemas import Context, Dataset, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord, IntakeError, load_authorized_dataset_bytes

from .collector import CollectedOutput
from .executor import SandboxExecutor, SandboxInfraError, SandboxRunnerError


@dataclass(frozen=True)
class DslRunOutcome:
    run_id: str
    image_digest: str
    outputs: dict[str, CollectedOutput]
    elapsed_ms: float
    container_start_ms: float
    exec_ms: float
    collect_ms: float
    cleanup_ms: float
    plan_sha256: str
    dataset_identities: tuple[tuple[Dataset, int], ...]
    container_id: str | None = None
    exit_code: int | None = None
    oom: bool = False
    timeout: bool = False
    cleanup_confirmed: bool = False
    log_truncated: bool = False
    python_import_ms: float | None = None


class DslRunnerError(SandboxRunnerError):
    pass


def _verify_snapshot_profile(
    store: RunStore, dataset: Dataset, profile: ProfileOut, raw: bytes,
) -> None:
    mismatch = "Profile does not match the frozen dataset header"
    cached = store.get_cached_profile(
        dataset.sha256, sheet=dataset.sheet, parser_profile_id=dataset.parser_profile_id,
        profile_version=profile_cache_version(dataset.header_row, dataset.text_columns),
    )
    try:
        if cached is not None:
            cached_profile = ProfileOut.model_validate_json(cached)
            if [(col.id, col.label, col.kind) for col in profile.columns] != [
                (col.id, col.label, col.kind) for col in cached_profile.columns
            ]:
                raise DslRunnerError("SCHEMA_INVALID", mismatch)
    except ValidationError as exc:
        raise DslRunnerError("SCHEMA_INVALID", mismatch) from exc

    if dataset.parser_profile_id == "csv_utf8_v1":
        if csv.field_size_limit() < config.INPUT_MAX_BYTES:
            csv.field_size_limit(config.INPUT_MAX_BYTES)
        try:
            with TextIOWrapper(BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
                header = next(islice(csv.reader(stream, strict=True), dataset.header_row - 1, None), [])
        except (UnicodeDecodeError, csv.Error) as exc:
            raise DslRunnerError("SCHEMA_INVALID", mismatch) from exc
        if [_HEADER_CONTROLS.sub(" ", label).strip()[:128] for label in header] != [
            column.label for column in profile.columns
        ]:
            raise DslRunnerError("SCHEMA_INVALID", mismatch)
    elif dataset.parser_profile_id in XLSX_PARSER_PROFILES and not raw.startswith(b"PK\x03\x04"):
        raise DslRunnerError("INPUT_INVALID", "Excel (.xlsx) file must start with a ZIP signature")


def run_dsl_plan(
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    *,
    session_id: str,
    ctx: Context,
    validated: ValidatedPlan,
    profiles: Mapping[str, ProfileOut],
    dataset_records: Sequence[DatasetRecord] | None = None,
    inputs_root: Path | None = None,
    authorized_period_end_overrides: frozenset[str] = frozenset(),
    allow_explicit_zero_risk_free: bool = False,
    deadline_monotonic: float | None = None,
) -> DslRunOutcome:
    started = monotonic()
    deadline = started + ctx.remaining_ms / 1000 if deadline_monotonic is None else deadline_monotonic
    try:
        plan = validated.plan.model_copy(deep=True)
        current = validate_plan(
            plan, ctx=ctx, profiles=profiles,
            authorized_period_end_overrides=authorized_period_end_overrides,
            allow_explicit_zero_risk_free=allow_explicit_zero_risk_free,
        )
        if current != validated:
            raise DslRunnerError("INVARIANT_VIOLATION", "Validated plan changed before execution")
        if dataset_records is not None and tuple(record.dataset for record in dataset_records) != tuple(ctx.datasets):
            raise DslRunnerError("POLICY_DENIED", "Frozen dataset registrations do not match the context")
        inputs = {}
        identities = []
        for index, dataset in enumerate(ctx.datasets):
            authorized = store.get_dataset_version(session_id, dataset)
            if authorized is None:
                raise DslRunnerError("POLICY_DENIED", "Frozen dataset is not authorized for session")
            version = dataset_records[index].version if dataset_records is not None else authorized
            record, raw = load_authorized_dataset_bytes(
                store, session_id=session_id, dataset_id=dataset.id, version=version,
                inputs_root=inputs_root,
            )
            if record.dataset != dataset:
                raise DslRunnerError("INFRA_ERROR", "Frozen dataset identity changed before execution")
            if record.parser_profile_id not in SUPPORTED_PARSER_PROFILES:
                raise DslRunnerError("INPUT_INVALID", "Unsupported parser profile")
            profile = profiles.get(dataset.id)
            if profile is None:
                raise DslRunnerError("SCHEMA_INVALID", "Profile does not match the frozen dataset header")
            _verify_snapshot_profile(store, dataset, profile, raw)
            extension = ".xlsx" if record.parser_profile_id in XLSX_PARSER_PROFILES else ".csv"
            inputs[f"{record.dataset_id}{extension}"] = raw
            identities.append((record.dataset, record.version))

    except (PlanValidationError, IntakeError) as exc:
        raise DslRunnerError(exc.code, str(exc)) from exc
    except sqlite3.Error as exc:
        raise DslRunnerError("INFRA_ERROR", "Could not read the frozen dataset registration") from exc

    plan_sha256 = validated.plan_sha256
    ticket = {
        "mode": "dsl_run",
        "run_id": ctx.run_id,
        "plan": plan.model_dump(mode="json"),
        "plan_sha256": plan_sha256,
        "basis_card": current.basis_card.model_dump(mode="json"),
        "datasets": [dataset.model_dump(mode="json") for dataset, _ in identities],
        "profiles": {key: profile.model_dump(mode="json") for key, profile in profiles.items()},
    }
    try:
        remaining_sec = deadline - monotonic()
        if remaining_sec <= 0:
            raise DslRunnerError("BUDGET_EXHAUSTED", "Execution budget exhausted before container start")
        result = executor.run_container(
            ticket,
            image_id=image_id,
            inputs=inputs,
            session_id=session_id,
            timeout=min(config.TIMEOUT_EXEC_SEC, remaining_sec),
            deadline_monotonic=deadline,
            finalize_on_success=False,
            run_id=ctx.run_id,
        )
    except SandboxInfraError as exc:
        raise DslRunnerError(
            exc.code, "DSL sandbox is unavailable", container_triggered=exc.container_triggered,
        ) from exc
    except sqlite3.Error as exc:
        raise DslRunnerError("INFRA_ERROR", "Could not record DSL sandbox execution") from exc

    if result.error_code is not None or result.exit_code != 0:
        container_triggered = result.container_triggered or result.container_id is not None
        code = result.error_code or "INFRA_ERROR"
        hint = "DSL container failed"
        if result.error_code == "EXEC_ERROR":
            if result.exit_code == 4:
                code, hint = "INPUT_INVALID", "DSL input could not be decoded or parsed"
            elif result.exit_code == 3:
                code, hint = "RESOURCE_LIMIT", "DSL execution exceeded a resource limit"
            elif result.exit_code == 2:
                hint = "DSL execution failed"
            if result.exit_code in (2, 3, 4):
                try:
                    store.update_run_outcome(result.run_id, "FAILED", code, hint)
                except (sqlite3.Error, ValueError) as exc:
                    raise DslRunnerError(
                        "INFRA_ERROR", "Could not record DSL execution failure", container_triggered=container_triggered,
                        **result.telemetry(),
                    ) from exc
        raise DslRunnerError(code, hint, container_triggered=container_triggered, **result.telemetry())

    return DslRunOutcome(
        result.run_id, result.image_digest, result.outputs, (monotonic() - started) * 1000,
        plan_sha256=plan_sha256, dataset_identities=tuple(identities), **result.telemetry(),
    )
