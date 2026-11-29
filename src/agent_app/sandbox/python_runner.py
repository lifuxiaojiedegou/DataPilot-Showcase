"""Run a checked Python candidate against frozen inputs in a fresh sandbox."""

import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import cast

from pydantic import ValidationError

from agent_app import config
from agent_app.dsl.validator import PlanValidationError, ValidatedPythonIntent, validate_python_intent
from agent_app.runtime_core.tabular import SUPPORTED_PARSER_PROFILES, XLSX_PARSER_PROFILES
from agent_app.schemas import Candidate, Context, Dataset, Failure, FailureCode, ProfileOut, RunIn
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord, IntakeError, load_authorized_dataset_bytes

from .collector import CollectedOutput
from .dsl_runner import DslRunnerError, _verify_snapshot_profile
from .executor import RunResult, SandboxExecutor, SandboxInfraError
from .policy import PolicyDenied
from .python_check import CheckedCandidate, PythonShapeError, check_python_candidate


RETRIABLE_PYTHON_CODES = frozenset({
    "SYNTAX_ERROR", "SCHEMA_INVALID", "COLUMN_MISMATCH", "TYPE_ERROR", "MISSING_OUTPUT",
    "INVARIANT_VIOLATION",
})
NON_RETRIABLE_CODES = frozenset({
    "POLICY_DENIED", "TIMEOUT", "RESOURCE_LIMIT", "BUDGET_EXHAUSTED", "CANCELLED",
    "INFRA_ERROR", "INPUT_INVALID", "PROVIDER_ERROR", "INTERRUPTED", "DATA_AMBIGUOUS",
})
_KNOWN_CODES = RETRIABLE_PYTHON_CODES | NON_RETRIABLE_CODES
_ENTRYPOINT_EXIT_CODES = {
    "POLICY_DENIED": 2, "SYNTAX_ERROR": 2, "COLUMN_MISMATCH": 2, "TYPE_ERROR": 2,
    "RESOURCE_LIMIT": 3, "MISSING_OUTPUT": 5,
}

_QUOTED_VALUE = re.compile(r"""(?<!\w)(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\x60[^\x60]*\x60)""", re.DOTALL)
_ABSOLUTE_PATH_START = r"(?:[a-z]:[\\/]|\\\\|(?:~|\.\.?)?/)"
_PATH_WITH_EXTENSION = re.compile(
    rf"""(?i)(?<!\w){_ABSOLUTE_PATH_START}"""
    r"""(?:[^\\/:\r\n<>"'|,;()\[\]]+[\\/])*[^\\/:\r\n<>"'|,;()\[\]]+\.[a-z0-9_]{1,12}\b"""
)
_PATH = re.compile(
    rf"""(?i)(?<!\w)(?:{_ABSOLUTE_PATH_START}|[\w.-]+[\\/])[^\s<>"'|,;:()\[\]]+"""
)
_LINE_NUMBER = re.compile(r"(?i)\bline\s+\d+(?:\s*,?\s*column\s+\d+)?\b")
_HEX_ADDRESS = re.compile(r"(?i)\b0x[0-9a-f]+\b")
_RUN_IDENTIFIER = re.compile(
    r"(?i)\b(?:run_[a-z0-9_-]+|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|[a-f0-9]{16,})\b"
)
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_MAPPING_KEY_DIAGNOSTIC = re.compile(
    r"(?:KeyError|Exception): Required mapping key (?:[A-Za-z_][A-Za-z0-9_.-]{0,63}|key#[0-9a-f]{12}) is missing"
)


def sanitize_and_fingerprint_error(code: FailureCode, stage: str, raw_message: str) -> tuple[str, str]:
    if code == "COLUMN_MISMATCH" and _MAPPING_KEY_DIAGNOSTIC.fullmatch(raw_message):
        normalized = raw_message
    else:
        normalized = _QUOTED_VALUE.sub("<value>", raw_message)
        normalized = _PATH_WITH_EXTENSION.sub("<path>", normalized)
        normalized = _PATH.sub("<path>", normalized)
        normalized = _LINE_NUMBER.sub("line <n>", normalized)
        normalized = _HEX_ADDRESS.sub("<address>", normalized)
        normalized = _RUN_IDENTIFIER.sub("<id>", normalized)
        normalized = " ".join(_CONTROL.sub(" ", normalized).split())
    digest = sha256(f"{code}|{stage}|{normalized}".encode("utf-8", errors="replace")).hexdigest()
    return normalized[:240], digest


def make_failure(code: FailureCode, stage: str, raw_message: str) -> Failure:
    hint, digest = sanitize_and_fingerprint_error(code, stage, raw_message)
    return Failure(code=code, hint=hint, digest=digest)


@dataclass(frozen=True)
class PythonRunOutcome:
    run_id: str
    attempt: int
    image_digest: str
    outputs: dict[str, CollectedOutput]
    elapsed_ms: float
    container_start_ms: float
    exec_ms: float
    collect_ms: float
    cleanup_ms: float
    plan_sha256: str
    code_sha256: str
    code_id: str
    dataset_identities: tuple[tuple[Dataset, int], ...]
    container_id: str | None
    exit_code: int


class PythonRunnerError(RuntimeError):
    def __init__(
        self,
        code: FailureCode,
        hint: str,
        *,
        container_triggered: bool = False,
        exit_code: int | None = None,
        oom: bool = False,
        container_id: str | None = None,
    ) -> None:
        self.hint, self.error_fingerprint = sanitize_and_fingerprint_error(code, "SANDBOX_RUN", hint)
        super().__init__(self.hint)
        self.code = code
        self.retriable = code in RETRIABLE_PYTHON_CODES
        self.container_triggered = container_triggered
        self.exit_code = exit_code
        self.oom = oom
        self.container_id = container_id


def _classify_result(result: RunResult) -> tuple[FailureCode, str]:
    if result.error_code in NON_RETRIABLE_CODES:
        return cast(FailureCode, result.error_code), result.error_hint or "Python sandbox failed"
    if result.oom or result.exit_code == 137:
        return "RESOURCE_LIMIT", "Python sandbox exceeded its memory limit"
    if result.error_code in RETRIABLE_PYTHON_CODES:
        return cast(FailureCode, result.error_code), result.error_hint or "Python sandbox failed"
    if result.error_code not in (None, "EXEC_ERROR") or not result.exit_code:
        return "INFRA_ERROR", "Python sandbox did not report a completed execution"
    for line in reversed(result.stderr.decode("utf-8", errors="replace").splitlines()):
        if line.startswith("PYTHON_ERROR:"):
            _, _, payload = line.partition(":")
            code, _, message = payload.partition(":")
            if _ENTRYPOINT_EXIT_CODES.get(code) == result.exit_code:
                return cast(FailureCode, code), message.strip() or "Python candidate failed"
    if result.exit_code == 3:
        return "RESOURCE_LIMIT", "Python candidate exceeded a resource limit"
    if result.exit_code == 5:
        return "MISSING_OUTPUT", "Python candidate did not produce a required output"
    return "TYPE_ERROR", "Python candidate exited unsuccessfully"


def run_python_candidate(
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    *,
    session_id: str,
    ctx: Context,
    validated: ValidatedPythonIntent,
    profiles: Mapping[str, ProfileOut],
    candidate: Candidate,
    checked: CheckedCandidate,
    attempt: int,
    dataset_records: Sequence[DatasetRecord] | None = None,
    inputs_root: Path | None = None,
    authorized_python_approvals: frozenset[str] = frozenset(),
    authorized_period_end_overrides: frozenset[str] = frozenset(),
    deadline_monotonic: float | None = None,
) -> PythonRunOutcome:
    started = monotonic()
    deadline = started + ctx.remaining_ms / 1000 if deadline_monotonic is None else deadline_monotonic
    try:
        current = validate_python_intent(
            validated.intent.model_copy(deep=True), ctx=ctx, profiles=profiles,
            authorized_python_approvals=authorized_python_approvals,
            authorized_period_end_overrides=authorized_period_end_overrides,
        )
        if current != validated:
            raise PythonRunnerError("POLICY_DENIED", "Validated Python intent changed before execution")
        if check_python_candidate(candidate) != checked:
            raise PythonRunnerError("POLICY_DENIED", "Checked Python candidate changed before execution")
        run_in = RunIn(ctx=ctx, attempt=attempt, plan_sha256=current.plan_sha256, code_id=checked.code_id)

        if dataset_records is not None and tuple(record.dataset for record in dataset_records) != tuple(ctx.datasets):
            raise PythonRunnerError("POLICY_DENIED", "Frozen dataset registrations do not match the context")
        inputs = {"candidate.py": checked.python.encode("utf-8")}
        identities = []
        for index, dataset in enumerate(ctx.datasets):
            version = (
                dataset_records[index].version if dataset_records is not None
                else store.get_dataset_version(session_id, dataset)
            )
            if version is None:
                raise PythonRunnerError("POLICY_DENIED", "Frozen dataset is not authorized for session")
            record, raw = load_authorized_dataset_bytes(
                store, session_id=session_id, dataset_id=dataset.id, version=version,
                inputs_root=inputs_root,
            )
            if record.dataset != dataset:
                raise PythonRunnerError("INFRA_ERROR", "Frozen dataset identity changed before execution")
            if record.parser_profile_id not in SUPPORTED_PARSER_PROFILES:
                raise PythonRunnerError("INPUT_INVALID", "Unsupported parser profile")
            _verify_snapshot_profile(store, dataset, profiles[dataset.id], raw)
            extension = ".xlsx" if record.parser_profile_id in XLSX_PARSER_PROFILES else ".csv"
            inputs[f"{record.dataset_id}{extension}"] = raw
            identities.append((record.dataset, version))
    except (PlanValidationError, IntakeError, DslRunnerError, PythonShapeError) as exc:
        code = cast(FailureCode, exc.code) if exc.code in _KNOWN_CODES else "INFRA_ERROR"
        raise PythonRunnerError(code, str(exc)) from exc
    except ValidationError as exc:
        raise PythonRunnerError("SCHEMA_INVALID", "Python sandbox request does not match the run contract") from exc
    except sqlite3.Error as exc:
        raise PythonRunnerError("INFRA_ERROR", "Could not read the frozen dataset registration") from exc

    ticket = {
        "mode": "python_run",
        "run_id": ctx.run_id,
        "attempt": run_in.attempt,
        "code_id": run_in.code_id,
        "code_sha256": checked.code_sha256,
        "plan_sha256": run_in.plan_sha256,
        "intent": current.intent.model_dump(mode="json"),
        "basis_card": current.basis_card.model_dump(mode="json"),
        "datasets": [dataset.model_dump(mode="json") for dataset, _ in identities],
        "profiles": {key: profile.model_dump(mode="json") for key, profile in profiles.items()},
    }
    remaining_sec = deadline - monotonic()
    if remaining_sec <= 0:
        raise PythonRunnerError("BUDGET_EXHAUSTED", "Execution budget exhausted before container start")
    primary_dataset, primary_version = identities[0]
    try:
        result = executor.run_container(
            ticket, image_id=image_id, inputs=inputs, session_id=session_id, dataset_id=primary_dataset.id,
            dataset_version=primary_version, attempt=attempt,
            timeout=min(config.TIMEOUT_EXEC_SEC, remaining_sec), finalize_on_success=False, run_id=ctx.run_id,
        )
    except SandboxInfraError as exc:
        code = cast(FailureCode, exc.code) if exc.code in _KNOWN_CODES else "INFRA_ERROR"
        raise PythonRunnerError(code, "Python sandbox is unavailable") from exc
    except PolicyDenied as exc:
        raise PythonRunnerError("POLICY_DENIED", "Python sandbox policy rejected the run") from exc
    except sqlite3.Error as exc:
        raise PythonRunnerError("INFRA_ERROR", "Could not record Python sandbox execution") from exc

    container_triggered = result.container_triggered or result.container_id is not None
    if result.run_id != ctx.run_id:
        raise PythonRunnerError(
            "INFRA_ERROR", "Python sandbox returned a different run ID", container_triggered=container_triggered,
        )
    if result.error_code is not None or result.exit_code != 0:
        code, raw_message = _classify_result(result)
        error = PythonRunnerError(
            code, raw_message, container_triggered=container_triggered, exit_code=result.exit_code,
            oom=result.oom or result.exit_code == 137, container_id=result.container_id,
        )
        if result.container_id is not None:
            try:
                row = store.get_run(ctx.run_id)
                if (
                    row is not None and row["session_id"] == session_id and row["attempt"] == attempt
                    and row["container_id"] == result.container_id
                    and row["status"] in {"FAILED", "RUNNING"}
                    and code not in {"INFRA_ERROR", "CANCELLED"}
                ):
                    store.update_run_outcome(
                        ctx.run_id, "FAILED", code, error.hint, expected_status=row["status"],
                        expected_attempt=attempt,
                    )
            except (sqlite3.Error, ValueError) as exc:
                raise PythonRunnerError(
                    "INFRA_ERROR", "Could not record Python execution failure", container_triggered=True,
                    exit_code=error.exit_code, oom=error.oom, container_id=error.container_id,
                ) from exc
        raise error

    return PythonRunOutcome(
        run_id=result.run_id, attempt=attempt, image_digest=result.image_digest, outputs=result.outputs,
        elapsed_ms=(monotonic() - started) * 1000, container_start_ms=result.container_start_ms,
        exec_ms=result.exec_ms, collect_ms=result.collect_ms, cleanup_ms=result.cleanup_ms,
        plan_sha256=current.plan_sha256, code_sha256=checked.code_sha256, code_id=checked.code_id,
        dataset_identities=tuple(identities), container_id=result.container_id, exit_code=result.exit_code,
    )
