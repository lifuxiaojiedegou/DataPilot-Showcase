"""Run the offline analysis pipeline through explicit LangGraph nodes."""

import re
import shutil
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Literal, TypeVar, TypedDict, get_args
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agent_app import config
from agent_app.budget import (
    BudgetConfig, BudgetExhaustedError, BudgetGuard, DeliveryUncertainError, TransportRetryableError,
    consume_model_usage, estimate_tokens_upper_bound, get_model_metadata,
)
from agent_app.dsl.validator import (
    PlanErrorCode, PlanValidationError, ValidatedPlan, ValidatedPythonIntent,
    validate_decision, validate_plan, validate_python_intent,
)
from agent_app.planner.base import CodegenProvider, PlannerProvider
from agent_app.planner.service import safe_plan_feedback
from agent_app.sandbox.dsl_runner import DslRunOutcome, DslRunnerError, run_dsl_plan
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.profile_runner import ProfileExecutionError, project_columns_for_plan, run_profile_dataset
from agent_app.sandbox.python_check import CheckedCandidate, PythonShapeError, check_python_candidate
from agent_app.sandbox.python_runner import (
    RETRIABLE_PYTHON_CODES, PythonRunOutcome, PythonRunnerError, make_failure, run_python_candidate,
)
from agent_app.schemas import (
    Answer, BoundaryAnswer, Candidate, CodegenIn, Context, Failure, FailureCode, HealIn, PlanIn, PlanOut,
    ProfileOut, PythonIntent, TerminalDecision,
)
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord, IntakeError
from agent_app.synthesize.templates import synthesize_answer
from agent_app.verify.verifier import VerificationError, VerifiedBundle, verify_and_publish, verify_and_publish_python

from .trace import EventName, EventStatus, RouteName, StateName, TraceWriter, audit_failure_category, finite_cost

_T = TypeVar("_T")


@dataclass(frozen=True)
class GraphRunOutcome:
    trace_id: str
    run_id: str
    status: Literal["completed", "failed"]
    plan_retry_count: int
    heal_count: int
    dsl_run_count: int
    container_triggered: bool
    elapsed_ms: float
    trace_path: Path
    bundle: VerifiedBundle | None
    answer: Answer | None
    failure: Failure | None
    python_run_count: int = 0
    attempts: tuple[dict[str, object], ...] = ()
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    cost_usd: float | None = 0.0
    model_call_count: int = 0
    usage_source: str | None = "offline_fixture"


class _State(TypedDict, total=False):
    last_node: StateName
    profiles: dict[str, ProfileOut]
    plan_in: PlanIn
    validated_plan: ValidatedPlan
    validated_intent: ValidatedPythonIntent
    route: RouteName
    plan_retry_count: int
    pending_retry: bool
    retry_feedback: str | None
    retry_code: PlanErrorCode | None
    dsl_run_count: int
    container_triggered: bool
    dsl_outcome: DslRunOutcome
    python_outcome: PythonRunOutcome | None
    python_run_count: int
    heal_count: int
    attempts: tuple[dict[str, object], ...]
    candidate: Candidate | None
    checked_candidate: CheckedCandidate | None
    pending_heal: Failure | None
    seen_fingerprints: frozenset[tuple[str, StateName, str]]
    bundle: VerifiedBundle | None
    answer: Answer
    failure: Failure


def _failure(state: StateName, code: str, hint: str) -> Failure:
    if code not in get_args(FailureCode):
        code = "INFRA_ERROR"
    return Failure(code=code, hint=hint, digest=sha256(f"{state}:{code}:{hint}".encode("utf-8")).hexdigest())


def _budget_failure(state: StateName) -> Failure:
    return _failure(state, "BUDGET_EXHAUSTED", "Remaining execution time budget is exhausted")


def run_m1_graph(
    *,
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    planner: PlannerProvider,
    session_id: str,
    question: str,
    dataset_records: Sequence[DatasetRecord],
    published_root: Path,
    logs_root: Path,
    inputs_root: Path | None = None,
    max_plan_retries: int = 2,
    global_timeout_ms: int = 180_000,
    run_id: str | None = None,
    started_monotonic: float | None = None,
    authorized_period_end_overrides: frozenset[str] = frozenset(),
    allow_explicit_zero_risk_free: bool = False,
    codegen: CodegenProvider | None = None,
    authorized_python_approvals: frozenset[str] = frozenset(),
    max_heals: int = 2,
    budget_config: BudgetConfig | None = None,
    budget_clock: Callable[[], datetime] | None = None,
) -> GraphRunOutcome:
    started = monotonic() if started_monotonic is None else started_monotonic
    started_utc = datetime.now(timezone.utc).isoformat()
    if not 0 <= max_plan_retries <= 2:
        raise ValueError("max_plan_retries must be between zero and two")
    if not 0 <= max_heals <= 2:
        raise ValueError("max_heals must be between zero and two")
    if run_id is None:
        run_id = f"run_{uuid4().hex}"
    trace = TraceWriter(logs_root, trace_id=f"trace_{uuid4().hex}", run_id=run_id)
    guard = BudgetGuard(store, run_id=run_id, config=budget_config, clock=budget_clock)
    records = tuple(dataset_records)
    published_bundle: VerifiedBundle | None = None
    decision_recorded = False
    python_route = False
    python_outcome: PythonRunOutcome | None = None
    stage_model_calls: list[dict] = []
    stage_model_ms: float | None = None
    total_model_ms: float | None = None
    stage_verify_ms: float | None = None
    total_verify_ms: float | None = None
    stage_container: dict[str, object] = {}
    latest_container: dict[str, object] = {}

    def capture_container(result: object) -> None:
        nonlocal stage_container, latest_container
        stage_container = {
            key: getattr(result, key, None) for key in (
                "container_id", "oom", "timeout", "cleanup_confirmed", "log_truncated",
                "python_import_ms", "container_start_ms", "exec_ms", "collect_ms", "cleanup_ms",
            )
        }
        stage_container["container_exit_code"] = getattr(result, "exit_code", None)
        latest_container = stage_container

    def call_model(
        provider: PlannerProvider | CodegenProvider,
        request: PlanIn | CodegenIn | HealIn,
        send: Callable[[], _T],
        *,
        stage: Literal["PLAN", "CODEGEN", "SELF_HEAL"],
        state: _State,
        route: Literal["python"] | None,
        attempt: int,
        feedback: str | None = None,
    ) -> _T:
        nonlocal stage_model_ms, total_model_ms
        metadata = get_model_metadata(provider, stage)
        estimate = max(
            estimate_tokens_upper_bound(request.model_dump_json() + (feedback or "")),
            metadata.input_tokens or 0,
        )
        for is_retry in (False, True):
            price = guard.check_before_request(
                stage=stage, route=route, provider=metadata.provider, model_alias=metadata.model_alias,
                estimated_input_tokens=estimate, max_output_tokens=metadata.max_output_tokens,
                attempt=attempt, is_transport_retry=is_retry,
            )
            if remaining_ms() == 0:
                raise BudgetExhaustedError("Remaining execution time budget is exhausted")
            if is_retry:
                write_event(
                    state, stage, "retry", "retrying", datetime.now(timezone.utc).isoformat(), None,
                    retry_failure=_failure(stage, "PROVIDER_ERROR", "Confirmed undelivered transport attempt"),
                )
            model_started = monotonic()
            call_status: Literal["succeeded", "failed", "uncertain"] = "succeeded"
            undelivered = False
            try:
                response = send()
            except TransportRetryableError:
                call_status = "failed"
                undelivered = True
                if is_retry or stage == "SELF_HEAL":
                    raise
            except DeliveryUncertainError:
                call_status = "uncertain"
                raise
            except BaseException:
                call_status = "failed"
                raise
            finally:
                elapsed = (monotonic() - model_started) * 1000
                stage_model_ms = (stage_model_ms or 0.0) + elapsed
                total_model_ms = (total_model_ms or 0.0) + elapsed
                call_metadata = metadata
                with suppress(Exception):
                    call_metadata = consume_model_usage(provider, metadata)
                usage = guard.record_call(
                    stage=stage, metadata=call_metadata, price=price,
                    estimated_input_tokens=estimate, attempt=attempt, is_transport_retry=is_retry,
                    status=call_status, undelivered=undelivered,
                )
                stage_model_calls.append(asdict(usage))
            if not undelivered:
                return response
        raise AssertionError("Model transport retry loop exited without a result")

    def remaining_ms() -> int:
        return max(0, int(global_timeout_ms - (monotonic() - started) * 1000))

    def ensure_failed_run_recorded(failure: Failure, *, attempt: int) -> None:
        existing = store.get_run(run_id)
        if existing is None:
            store.record_failed_run(
                run_id, session_id=session_id, error_code=failure.code, error_hint=failure.hint,
                **({"attempt": attempt} if python_route else {}),
            )
        elif python_route:
            if existing["status"] in {"RUNNING", "FAILED"}:
                store.record_terminal_failure(
                    run_id, attempt=attempt, error_code=failure.code, error_hint=failure.hint,
                )
        elif existing["status"] == "RUNNING":
            store.update_run_outcome(run_id, "FAILED", failure.code, failure.hint, expected_status="RUNNING")

    def profile(state: _State) -> _State:
        profiles: dict[str, ProfileOut] = {}
        updates: _State = {"profiles": profiles}
        try:
            budget = remaining_ms()
            if budget == 0:
                return {"failure": _budget_failure("PROFILE")}
            ctx = Context(
                run_id=run_id, datasets=[record.dataset for record in records], policy_id="m1",
                remaining_ms=budget, plan_retry_count=state["plan_retry_count"], heal_count=0,
            )
            for record in records:
                budget = remaining_ms()
                if budget == 0:
                    return {**updates, "failure": _budget_failure("PROFILE")}
                result = run_profile_dataset(
                    executor, store, image_id, session_id=session_id, dataset_id=record.dataset_id,
                    dataset_version=record.version, inputs_root=inputs_root,
                    timeout=min(config.TIMEOUT_PROFILE_SEC, budget / 1000),
                )
                profiles[record.dataset_id] = result.profile
                if result.container_triggered:
                    capture_container(result)
                updates["container_triggered"] = updates.get("container_triggered", False) or result.container_triggered
            budget = remaining_ms()
            if budget == 0:
                return {**updates, "failure": _budget_failure("PROFILE")}
            updates["plan_in"] = PlanIn(
                ctx=ctx.model_copy(update={"remaining_ms": budget}), question=question, catalog_id="m1",
                available_columns=project_columns_for_plan(
                    [column for result in profiles.values() for column in result.columns], question,
                ),
            )
        except (IntakeError, ProfileExecutionError) as exc:
            if isinstance(exc, ProfileExecutionError) and exc.container_triggered:
                capture_container(exc)
                updates["container_triggered"] = True
            updates["failure"] = (
                _budget_failure("PROFILE") if exc.code != "INFRA_ERROR" and remaining_ms() == 0
                else _failure("PROFILE", exc.code, "Dataset profiling failed")
            )
        except ValidationError:
            updates["failure"] = _failure("PROFILE", "SCHEMA_INVALID", "Profiling input failed validation")
        except (OSError, sqlite3.Error):
            updates["failure"] = _failure("PROFILE", "INFRA_ERROR", "Could not access the dataset registration")
        return updates

    def plan(state: _State) -> _State:
        nonlocal decision_recorded, python_route
        budget = remaining_ms()
        if budget == 0:
            return {"failure": _budget_failure("PLAN"), "pending_retry": False}
        count = state["plan_retry_count"]
        pending_retry = state.get("pending_retry", False)
        updates: _State = {"pending_retry": False}
        if pending_retry:
            count += 1
        ctx = state["plan_in"].ctx.model_copy(update={"remaining_ms": budget, "plan_retry_count": count})
        plan_in = state["plan_in"].model_copy(update={"ctx": ctx})
        if pending_retry:
            if remaining_ms() == 0:
                return {"failure": _budget_failure("PLAN"), "pending_retry": False}
            updates["plan_retry_count"] = count
            write_event({**state, **updates}, "PLAN", "retry", "retrying", datetime.now(timezone.utc).isoformat(), None)
        try:
            proposal = call_model(
                planner, plan_in, lambda: planner.propose_plan(
                    plan_in.model_copy(deep=True), retry_feedback=state.get("retry_feedback"), retry_index=count,
                ),
                stage="PLAN", state={**state, **updates}, route=None, attempt=count + 1,
                feedback=state.get("retry_feedback"),
            )
        except BudgetExhaustedError as exc:
            return {**updates, "failure": _failure("PLAN", exc.code, exc.hint)}
        except PlanValidationError as exc:
            code = exc.code
        except ValidationError:
            code = "SCHEMA_INVALID"
        except Exception:
            return {**updates, "failure": _failure("PLAN", "PROVIDER_ERROR", "Planner provider failed")}
        else:
            if isinstance(proposal, PythonIntent) or (isinstance(proposal, dict) and proposal.get("route") == "python"):
                python_route = True
                updates["route"] = "python"
                raw = proposal.model_dump() if isinstance(proposal, PythonIntent) else proposal
                approval_id = raw.get("approval_id")
                if not isinstance(approval_id, str) or approval_id not in authorized_python_approvals:
                    return {**updates, "failure": _failure(
                        "PLAN", "POLICY_DENIED", "Python route requires explicit run-bound approval",
                    )}
                try:
                    validated_intent = validate_python_intent(
                        PythonIntent.model_validate(raw), ctx=ctx, profiles=state["profiles"],
                        authorized_python_approvals=authorized_python_approvals,
                        authorized_period_end_overrides=authorized_period_end_overrides,
                    )
                except PlanValidationError as exc:
                    return {**updates, "failure": _failure("PLAN", exc.code, exc.hint)}
                except ValidationError:
                    return {**updates, "failure": _failure("PLAN", "SCHEMA_INVALID", "Python intent failed validation")}
                if remaining_ms() == 0:
                    return {**updates, "failure": _budget_failure("PLAN")}
                return {
                    **updates, "validated_intent": validated_intent,
                    "retry_feedback": None, "retry_code": None,
                }
            try:
                is_decision = isinstance(proposal, TerminalDecision) or (
                    isinstance(proposal, dict) and proposal.get("route") == "decision"
                )
                if is_decision:
                    decision = TerminalDecision.model_validate(
                        proposal.model_dump() if isinstance(proposal, TerminalDecision) else proposal,
                    )
                    boundary_answer = validate_decision(
                        decision, ctx=ctx, profiles=state["profiles"], question=plan_in.question,
                    )
                    if remaining_ms() == 0:
                        return {**updates, "failure": _budget_failure("PLAN")}
                    first = records[0] if records else None
                    store.record_completed_decision_run(
                        run_id, session_id=session_id,
                        dataset_id=first.dataset_id if first is not None else None,
                        dataset_version=first.version if first is not None else None,
                    )
                    decision_recorded = True
                    return {
                        **updates, "route": "decision", "answer": boundary_answer,
                        "retry_feedback": None, "retry_code": None,
                    }
                plan_out = PlanOut.model_validate(proposal.model_dump() if isinstance(proposal, PlanOut) else proposal)
                validated = validate_plan(
                    plan_out, ctx=ctx, profiles=state["profiles"],
                    authorized_period_end_overrides=authorized_period_end_overrides,
                    allow_explicit_zero_risk_free=allow_explicit_zero_risk_free,
                )
            except PlanValidationError as exc:
                code = exc.code
            except ValidationError:
                code = "SCHEMA_INVALID"
            except sqlite3.Error:
                return {**updates, "failure": _failure("PLAN", "INFRA_ERROR", "Could not record the decision run")}
            else:
                if remaining_ms() == 0:
                    return {**updates, "failure": _budget_failure("PLAN")}
                return {
                    **updates, "route": "dsl", "validated_plan": validated,
                    "retry_feedback": None, "retry_code": None,
                }

        feedback = safe_plan_feedback(code)
        if remaining_ms() == 0 or code == "BUDGET_EXHAUSTED":
            return {**updates, "failure": _budget_failure("PLAN")}
        if count < max_plan_retries:
            return {**updates, "pending_retry": True, "retry_feedback": feedback, "retry_code": code}
        return {**updates, "failure": _failure("PLAN", code, feedback)}

    def dsl_run(state: _State) -> _State:
        budget = remaining_ms()
        if budget == 0:
            return {"failure": _budget_failure("DSL_RUN")}
        ctx = state["plan_in"].ctx.model_copy(update={
            "remaining_ms": budget, "plan_retry_count": state["plan_retry_count"],
        })
        updates: _State = {}
        try:
            updates["dsl_outcome"] = run_dsl_plan(
                executor, store, image_id, session_id=session_id, ctx=ctx,
                validated=state["validated_plan"], profiles=state["profiles"], inputs_root=inputs_root,
                authorized_period_end_overrides=authorized_period_end_overrides,
                allow_explicit_zero_risk_free=allow_explicit_zero_risk_free,
                deadline_monotonic=started + global_timeout_ms / 1000,
            )
            capture_container(updates["dsl_outcome"])
        except DslRunnerError as exc:
            updates["failure"] = _failure("DSL_RUN", exc.code, "DSL execution failed")
            if not exc.container_triggered:
                return updates
            capture_container(exc)
        updates.update(dsl_run_count=state["dsl_run_count"] + 1, container_triggered=True)
        return updates

    def python_context(state: _State, budget: int) -> Context:
        return state["plan_in"].ctx.model_copy(deep=True, update={
            "remaining_ms": budget, "plan_retry_count": state["plan_retry_count"],
            "heal_count": state["heal_count"],
        })

    def python_failure(
        state: _State, stage: StateName, failure: Failure, *, run_details: dict[str, object] | None = None,
        retriable: bool = True,
    ) -> _State:
        attempt: dict[str, object] = {
            "attempt": state["heal_count"] + 1, "stage": stage, "status": "failed",
            "error_code": failure.code, "error_fingerprint": failure.digest,
        }
        if checked := state.get("checked_candidate"):
            attempt.update(code_id=checked.code_id, code_sha256=checked.code_sha256)
        if run_details:
            attempt.update(run_details)
        updates: _State = {"attempts": (*state["attempts"], attempt), "pending_heal": None}
        key = (failure.code, stage, failure.digest)
        seen = state["seen_fingerprints"]
        if (
            retriable and failure.code in RETRIABLE_PYTHON_CODES and state["heal_count"] < max_heals
            and key not in seen and remaining_ms() > 0
        ):
            return {**updates, "pending_heal": failure, "seen_fingerprints": seen | {key}}
        return {**updates, "failure": failure}

    def request_candidate(state: _State, *, healing: bool = False) -> _State:
        stage = "SELF_HEAL" if healing else "CODEGEN"
        budget = remaining_ms()
        if budget == 0:
            failure = _budget_failure(stage)
            if healing:
                return {"failure": failure, "pending_heal": None}
            return python_failure(state, stage, failure, retriable=False)
        if codegen is None:
            return python_failure(state, stage, make_failure("INFRA_ERROR", stage, "Codegen provider is unavailable"))
        updates: _State = {"candidate": None, "checked_candidate": None, "pending_heal": None}
        intent = state["validated_intent"].intent.model_copy(deep=True)
        if healing:
            failure = state["pending_heal"]
            assert failure is not None
            if state["heal_count"] >= max_heals:
                return {"failure": failure, "pending_heal": None}
            updates["heal_count"] = state["heal_count"] + 1
            previous = state.get("candidate")
            ctx = python_context({**state, **updates}, budget)
            request = HealIn(
                ctx=ctx, plan=intent, previous_candidate=previous.model_copy(deep=True) if previous else None,
                failure=failure.model_copy(deep=True),
            )
            write_event(
                {**state, "heal_count": updates["heal_count"]}, "SELF_HEAL", "retry", "retrying",
                datetime.now(timezone.utc).isoformat(), None,
            )
        else:
            request = CodegenIn(ctx=python_context(state, budget), plan=intent, sdk_version="sandbox_py_v1")
        current = {**state, **updates}
        try:
            def send() -> Candidate:
                if isinstance(request, HealIn):
                    return codegen.heal_code(request.model_copy(deep=True))
                return codegen.generate_code(request.model_copy(deep=True))

            proposal = call_model(
                codegen, request, send, stage=stage, state=current, route="python",
                attempt=current["heal_count"] if healing else 1,
            )
        except BudgetExhaustedError as exc:
            failure = make_failure(exc.code, stage, exc.hint)
            return {**updates, **python_failure(current, stage, failure, retriable=False)}
        except ValidationError:
            failure = make_failure("SCHEMA_INVALID", "CODEGEN", "Provider candidate failed schema validation")
        except Exception:
            failure = make_failure("PROVIDER_ERROR", stage, "Codegen provider failed")
            return {**updates, **python_failure(current, stage, failure)}
        else:
            try:
                candidate = Candidate.model_validate(proposal.model_dump() if isinstance(proposal, Candidate) else proposal)
                updates["candidate"] = candidate
                updates["checked_candidate"] = check_python_candidate(candidate)
            except ValidationError:
                failure = make_failure("SCHEMA_INVALID", "CODEGEN", "Provider candidate failed schema validation")
            except PythonShapeError as exc:
                failure = make_failure(exc.code, "CODEGEN", exc.hint)
            else:
                if remaining_ms() == 0:
                    return {**updates, **python_failure(current, stage, _budget_failure(stage))}
                return updates
        return {**updates, **python_failure(current, "CODEGEN", failure)}

    def sandbox_run(state: _State) -> _State:
        nonlocal python_outcome
        python_outcome = None
        updates: _State = {"python_outcome": None}
        budget = remaining_ms()
        if budget == 0:
            return {**updates, **python_failure(state, "SANDBOX_RUN", _budget_failure("SANDBOX_RUN"))}
        candidate, checked = state["candidate"], state["checked_candidate"]
        assert candidate is not None and checked is not None
        try:
            python_outcome = run_python_candidate(
                executor, store, image_id, session_id=session_id, ctx=python_context(state, budget),
                validated=state["validated_intent"], profiles=state["profiles"], candidate=candidate,
                checked=checked, attempt=state["heal_count"] + 1, dataset_records=records,
                inputs_root=inputs_root, authorized_python_approvals=authorized_python_approvals,
                authorized_period_end_overrides=authorized_period_end_overrides,
                deadline_monotonic=started + global_timeout_ms / 1000,
            )
        except PythonRunnerError as exc:
            if exc.container_triggered:
                capture_container(exc)
                updates.update(python_run_count=state["python_run_count"] + 1, container_triggered=True)
            failure = Failure(code=exc.code, hint=exc.hint, digest=exc.error_fingerprint)
            details = {"container_id": exc.container_id, "exit_code": exc.exit_code, "oom": exc.oom}
            return {**updates, **python_failure(
                state, "SANDBOX_RUN", failure, run_details=details, retriable=exc.retriable,
            )}
        capture_container(python_outcome)
        return {
            "python_outcome": python_outcome, "python_run_count": state["python_run_count"] + 1,
            "container_triggered": True,
        }

    def revoke_publication(bundle: VerifiedBundle, node: StateName, failure: Failure) -> Failure:
        nonlocal published_bundle
        try:
            store.revoke_run_artifacts(bundle.run_id, failure.code, failure.hint)
            try:
                shutil.rmtree(bundle.published_dir)
            except FileNotFoundError:
                if bundle.published_dir.exists() or bundle.published_dir.is_symlink():
                    raise
            store.clear_publication_dir(bundle.run_id)
        except (OSError, sqlite3.Error, ValueError):
            return _failure(node, "INFRA_ERROR", "Could not roll back the failed publication")
        published_bundle = None
        return failure

    def revoke_published_state(state: _State, node: StateName, failure: Failure) -> _State:
        bundle = state["bundle"]
        assert bundle is not None
        failure = revoke_publication(bundle, node, failure)
        updates: _State = {"failure": failure, "bundle": None}
        attempts = state["attempts"]
        if attempts and attempts[-1]["status"] == "succeeded":
            updates["attempts"] = (*attempts[:-1], {
                **attempts[-1], "status": "failed", "stage": node,
                "error_code": failure.code, "error_fingerprint": failure.digest,
            })
        return updates

    def verify(state: _State) -> _State:
        nonlocal published_bundle, stage_verify_ms, total_verify_ms
        python = state["route"] == "python"
        outcome = state.get("python_outcome") if python else state["dsl_outcome"]
        assert outcome is not None
        if outcome.run_id != run_id:
            return {"failure": _failure("VERIFY", "INVARIANT_VIOLATION", "Execution run identity changed")}
        if remaining_ms() == 0:
            failure = _budget_failure("VERIFY")
            try:
                store.update_run_outcome(
                    run_id, "FAILED", failure.code, failure.hint, expected_status="RUNNING",
                    **({"expected_attempt": outcome.attempt} if isinstance(outcome, PythonRunOutcome) else {}),
                )
            except (sqlite3.Error, ValueError):
                failure = _failure("VERIFY", "INFRA_ERROR", "Could not finalize the expired execution")
            if isinstance(outcome, PythonRunOutcome):
                return python_failure(state, "VERIFY", failure, run_details={
                    "container_id": outcome.container_id, "exit_code": outcome.exit_code,
                })
            return {"failure": failure}

        def check_budget() -> None:
            if remaining_ms() == 0:
                failure = _budget_failure("VERIFY")
                raise VerificationError(failure.code, failure.hint)

        verify_started = monotonic()
        try:
            if isinstance(outcome, PythonRunOutcome):
                bundle = verify_and_publish_python(
                    outcome, validated=state["validated_intent"], dataset_records=records,
                    inputs_root=inputs_root, published_root=published_root, store=store,
                    attempt_logs=state["attempts"], check_budget=check_budget,
                    executor=executor, image_id=image_id, deadline_monotonic=started + global_timeout_ms / 1000,
                    on_audit_container=capture_container,
                )
            else:
                bundle = verify_and_publish(
                    outcome, validated=state["validated_plan"], dataset_records=records,
                    published_root=published_root, store=store, check_budget=check_budget,
                )
            published_bundle = bundle
        except VerificationError as exc:
            if isinstance(outcome, PythonRunOutcome):
                code = exc.code if exc.code in get_args(FailureCode) else "INFRA_ERROR"
                return python_failure(
                    state, "VERIFY", make_failure(code, "VERIFY", exc.hint),
                    run_details={"container_id": outcome.container_id, "exit_code": outcome.exit_code},
                )
            if exc.code == "BUDGET_EXHAUSTED":
                return {"failure": _budget_failure("VERIFY")}
            return {"failure": _failure("VERIFY", exc.code, "DSL result verification failed")}
        finally:
            stage_verify_ms = (monotonic() - verify_started) * 1000
            total_verify_ms = (total_verify_ms or 0.0) + stage_verify_ms
        if remaining_ms() == 0:
            failure = revoke_publication(bundle, "VERIFY", _budget_failure("VERIFY"))
            if isinstance(outcome, PythonRunOutcome):
                return {**python_failure(state, "VERIFY", failure, run_details={
                    "container_id": outcome.container_id, "exit_code": outcome.exit_code,
                }), "bundle": None}
            return {"failure": failure, "bundle": None}
        if isinstance(outcome, PythonRunOutcome):
            return {"bundle": bundle, "attempts": tuple(bundle.replay_manifest["attempts"])}
        return {"bundle": bundle}

    def synthesize(state: _State) -> _State:
        bundle = state["bundle"]
        assert bundle is not None
        if remaining_ms() == 0:
            return revoke_published_state(state, "SYNTHESIZE", _budget_failure("SYNTHESIZE"))
        updates: _State
        try:
            updates = {"answer": synthesize_answer(bundle)}
        except VerificationError as exc:
            updates = {"failure": _failure("SYNTHESIZE", exc.code, "Published evidence failed verification")}
        except (OSError, ValueError):
            updates = {"failure": _failure("SYNTHESIZE", "INFRA_ERROR", "Could not render the verified answer")}
        if remaining_ms() == 0:
            updates = {"failure": _budget_failure("SYNTHESIZE")}
        if failure := updates.get("failure"):
            return revoke_published_state(state, "SYNTHESIZE", failure)
        return updates

    def write_event(
        state: _State, node: StateName, event: EventName, status: EventStatus,
        utc: str, duration: float | None,
        run_usage: dict[str, object] | None = None,
        *,
        retry_failure: Failure | None = None,
    ) -> None:
        bundle = state.get("bundle")
        failure = retry_failure or state.get("failure") or state.get("pending_heal")
        answer = state.get("answer")
        container = latest_container if event == "terminal" else stage_container if event == "exit" else {}
        triggered = state["container_triggered"] if event == "terminal" else bool(container)
        digest = image_id if triggered else None
        attempt_failed = failure.code if failure else state.get("retry_code") if status == "retrying" else None
        reason_code = (
            attempt_failed if attempt_failed
            else answer.outcome.reason_code if isinstance(answer, BoundaryAnswer)
            else None
        )
        fingerprint = failure.digest if failure else (
            _failure(node, attempt_failed, safe_plan_feedback(attempt_failed)).digest if attempt_failed else None
        )
        route = state.get("route") or ("dsl" if "validated_plan" in state else None)
        model: dict[str, object] = {}
        if run_usage is not None:
            calls = [dict(row) for row in run_usage["rows"]]
            model.update(
                model_ms=total_model_ms, model_call_count=run_usage["call_count"],
                input_tokens=run_usage["input_tokens"], output_tokens=run_usage["output_tokens"],
                cost_usd=run_usage["cost_usd"], usage_source=usage_source(run_usage["usage_sources"]),
            )
        elif event == "exit" and stage_model_calls:
            calls = stage_model_calls
            model.update(
                model_ms=stage_model_ms, model_call_count=len(calls),
                input_tokens=sum(call["input_tokens"] for call in calls),
                output_tokens=sum(call["output_tokens"] for call in calls),
                cost_usd=sum((call["cost_usd"] for call in calls), Decimal(0)),
                usage_source=usage_source([call["usage_source"] for call in calls]),
            )
        else:
            calls = []
        if calls:
            for key in ("provider", "model_alias", "prompt_version", "schema_version", "pricing_version"):
                values = {call[key] for call in calls}
                if len(values) == 1:
                    model[key] = values.pop()
        artifacts = None
        if event == "terminal" or (event == "exit" and node == "VERIFY" and bundle is not None):
            artifacts = [
                {key: row[key] for key in ("name", "size_bytes", "sha256")} for row in store.list_artifacts(run_id)
            ]
        trace.write(
            state=node, event=event, status=status, plan_retry_count=state["plan_retry_count"],
            reason_code=reason_code,
            route=route,
            verification_level=bundle.published.verification_level if bundle else None,
            started_at_utc=utc, duration_ms=duration, container_triggered=triggered,
            image_digest=digest if digest and re.fullmatch(r"sha256:[0-9a-f]{64}", digest) else None,
            attempt=state["heal_count"] + 1, heal_count=state["heal_count"],
            error_fingerprint=fingerprint,
            verify_ms=total_verify_ms if event == "terminal" else stage_verify_ms if event == "exit" else None,
            policy_version="m1" if triggered else None,
            artifacts=artifacts, audit_failure_category=audit_failure_category(attempt_failed),
            **model, **container,
        )

    def usage_source(sources: Sequence[str]) -> str:
        for source in ("estimated", "provider", "offline_fixture"):
            if source in sources:
                return source
        return "offline_fixture"

    def traced(name: StateName, handler):
        def node(state: _State) -> _State:
            nonlocal stage_model_ms, stage_verify_ms, stage_container
            stage_model_calls.clear()
            stage_model_ms = stage_verify_ms = None
            stage_container = {}
            start = monotonic()
            utc = datetime.now(timezone.utc).isoformat()
            write_event(state, name, "enter", "running", utc, None)
            updates = handler(state)
            current = {**state, **updates}
            retry = bool(updates.get("pending_retry") or updates.get("pending_heal"))
            duration = (monotonic() - start) * 1000
            status = "failed" if current.get("failure") else "retrying" if retry else "completed"
            write_event(current, name, "exit", status, utc, duration)
            return {**updates, "last_node": name}

        return node

    def after_profile(state: _State) -> Literal["PLAN", "__end__"]:
        return END if state.get("failure") else "PLAN"

    def after_plan(state: _State) -> Literal["PLAN", "DSL_RUN", "CODEGEN", "__end__"]:
        if state.get("failure"):
            return END
        if state.get("pending_retry"):
            return "PLAN"
        if state.get("route") == "python":
            return "CODEGEN"
        return END if state.get("route") == "decision" else "DSL_RUN"

    def after_dsl(state: _State) -> Literal["VERIFY", "__end__"]:
        return END if state.get("failure") else "VERIFY"

    def after_codegen(state: _State) -> Literal["SANDBOX_RUN", "SELF_HEAL", "__end__"]:
        if state.get("failure"):
            return END
        return "SELF_HEAL" if state.get("pending_heal") else "SANDBOX_RUN"

    def after_run(state: _State) -> Literal["VERIFY", "SELF_HEAL", "__end__"]:
        if state.get("failure"):
            return END
        return "SELF_HEAL" if state.get("pending_heal") else "VERIFY"

    def after_verify(state: _State) -> Literal["SYNTHESIZE", "SELF_HEAL", "__end__"]:
        if state.get("failure"):
            return END
        return "SELF_HEAL" if state.get("pending_heal") else "SYNTHESIZE"

    graph = StateGraph(_State)
    graph.add_node("PROFILE", traced("PROFILE", profile))
    graph.add_node("PLAN", traced("PLAN", plan))
    graph.add_node("DSL_RUN", traced("DSL_RUN", dsl_run))
    graph.add_node("CODEGEN", traced("CODEGEN", request_candidate))
    graph.add_node("SANDBOX_RUN", traced("SANDBOX_RUN", sandbox_run))
    graph.add_node("SELF_HEAL", traced("SELF_HEAL", lambda state: request_candidate(state, healing=True)))
    graph.add_node("VERIFY", traced("VERIFY", verify))
    graph.add_node("SYNTHESIZE", traced("SYNTHESIZE", synthesize))
    graph.add_edge(START, "PROFILE")
    graph.add_conditional_edges("PROFILE", after_profile)
    graph.add_conditional_edges("PLAN", after_plan)
    graph.add_conditional_edges("DSL_RUN", after_dsl)
    graph.add_conditional_edges("CODEGEN", after_codegen)
    graph.add_conditional_edges("SANDBOX_RUN", after_run)
    graph.add_conditional_edges("SELF_HEAL", after_codegen)
    graph.add_conditional_edges("VERIFY", after_verify)
    graph.add_edge("SYNTHESIZE", END)

    try:
        result = graph.compile().invoke({
            "plan_retry_count": 0, "dsl_run_count": 0, "container_triggered": False, "heal_count": 0,
            "python_run_count": 0, "attempts": (), "seen_fingerprints": frozenset(),
        })
        elapsed = (monotonic() - started) * 1000
        if not result.get("failure") and int(global_timeout_ms - elapsed) <= 0:
            if result.get("bundle") is not None:
                result.update(revoke_published_state(result, "SYNTHESIZE", _budget_failure("SYNTHESIZE")))
                result.pop("answer", None)
            elif decision_recorded:
                failure = _budget_failure("PLAN")
                store.update_run_outcome(run_id, "FAILED", failure.code, failure.hint, expected_status="SUCCEEDED")
                decision_recorded = False
                result["failure"] = failure
                result.pop("answer", None)
            elapsed = (monotonic() - started) * 1000
        status = "failed" if result.get("failure") else "completed"
        if status == "failed":
            ensure_failed_run_recorded(result["failure"], attempt=result["heal_count"] + 1)
        usage = store.get_run_model_usage(run_id)
        write_event(result, result["last_node"], "terminal", status, started_utc, elapsed, usage)
    except BaseException:
        with suppress(BaseException):
            failure = _failure("VERIFY", "INFRA_ERROR", "Graph execution aborted by infrastructure failure")
            existing = store.get_run(run_id)
            if published_bundle is not None:
                revoke_publication(published_bundle, "VERIFY", failure)
            elif existing is None:
                store.record_failed_run(run_id, session_id=session_id, error_code=failure.code, error_hint=failure.hint)
            elif not python_route or (
                python_outcome is not None and existing["attempt"] == python_outcome.attempt
                and existing["container_id"] == python_outcome.container_id
            ):
                publication = Path(existing["published_dir"]) if existing["published_dir"] else None
                dir_gone = True
                if publication is not None:
                    with suppress(OSError):
                        shutil.rmtree(publication)
                    dir_gone = not (publication.exists() or publication.is_symlink())
                if existing["status"] == "SUCCEEDED":
                    if store.list_artifacts(run_id):
                        store.revoke_run_artifacts(run_id, failure.code, failure.hint)
                    else:
                        store.update_run_outcome(
                            run_id, "FAILED", failure.code, failure.hint, expected_status="SUCCEEDED",
                        )
                elif existing["status"] == "RUNNING":
                    if dir_gone:
                        store.update_run_outcome(
                            run_id, "FAILED", failure.code, failure.hint, expected_status="RUNNING",
                        )
                    else:
                        store.mark_runs_interrupted([run_id])
                if publication is not None and dir_gone:
                    store.clear_publication_dir(run_id)
        raise
    return GraphRunOutcome(
        trace_id=trace.trace_id, run_id=run_id, status=status, plan_retry_count=result["plan_retry_count"],
        heal_count=result["heal_count"], dsl_run_count=result["dsl_run_count"],
        container_triggered=result["container_triggered"], python_run_count=result["python_run_count"],
        elapsed_ms=elapsed, trace_path=trace.path, bundle=result.get("bundle"), answer=result.get("answer"),
        failure=result.get("failure"), attempts=result["attempts"],
        input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
        cost_usd=finite_cost(usage["cost_usd"]), model_call_count=usage["call_count"],
        usage_source=usage_source(usage["usage_sources"]),
    )
