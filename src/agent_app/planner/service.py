"""Retry plan validation before any container execution."""

from collections.abc import Mapping
from dataclasses import dataclass

from agent_app.dsl.validator import (
    PlanErrorCode, PlanFeedbackDetail, PlanValidationError, ValidatedPlan, validate_decision, validate_plan,
)
from agent_app.schemas import BoundaryAnswer, PlanIn, PlanOut, ProfileOut, TerminalDecision

from .base import PlannerProvider

_RETRY_MESSAGES: dict[PlanErrorCode, str] = {
    "SCHEMA_INVALID": "Plan failed schema validation",
    "COLUMN_MISMATCH": "Plan references columns outside the input schema",
    "TYPE_ERROR": "Plan uses an incompatible type",
    "POLICY_DENIED": "Plan uses an operation or input outside the allowed scope",
    "BUDGET_EXHAUSTED": "Remaining execution time budget is exhausted",
}


def safe_plan_feedback(code: PlanErrorCode, *, detail: PlanFeedbackDetail | None = None) -> str:
    if detail is None:
        return f"{code}: {_RETRY_MESSAGES[code]}"
    message = f"{code}: [{detail.reason}] at {detail.location}. {detail.fix_hint}"
    if code == "SCHEMA_INVALID":
        return message.encode("utf-8")[:160].decode("utf-8", errors="ignore")
    return message[:256]


@dataclass(frozen=True)
class PlanningOutcome:
    validated: ValidatedPlan | None
    plan_retry_count: int
    retry_errors: tuple[str, ...]
    boundary_answer: BoundaryAnswer | None = None


def plan_with_retries(
    planner: PlannerProvider,
    plan_in: PlanIn,
    *,
    profiles: Mapping[str, ProfileOut],
    max_retries: int = 2,
    authorized_period_end_overrides: frozenset[str] = frozenset(),
    allow_explicit_zero_risk_free: bool = False,
) -> PlanningOutcome:
    plan_retry_count = plan_in.ctx.plan_retry_count
    if plan_in.ctx.remaining_ms <= 0:
        raise PlanValidationError(
            "BUDGET_EXHAUSTED", _RETRY_MESSAGES["BUDGET_EXHAUSTED"], plan_retry_count=plan_retry_count,
        )
    if not 0 <= max_retries <= 2:
        raise ValueError("max_retries must be between zero and two")

    retry_errors: list[str] = []
    feedback = None
    while True:
        ctx = plan_in.ctx.model_copy(update={"plan_retry_count": plan_retry_count})
        attempt = plan_in.model_copy(update={"ctx": ctx})
        try:
            try:
                proposal = planner.propose_plan(attempt, retry_feedback=feedback, retry_index=plan_retry_count)
            except PlanValidationError:
                raise
            except Exception:
                raise PlanValidationError("SCHEMA_INVALID", _RETRY_MESSAGES["SCHEMA_INVALID"]) from None
            if isinstance(proposal, TerminalDecision):
                boundary_answer = validate_decision(proposal, ctx=ctx, profiles=profiles, question=plan_in.question)
                return PlanningOutcome(None, plan_retry_count, tuple(retry_errors), boundary_answer)
            if not isinstance(proposal, PlanOut):
                raise PlanValidationError("SCHEMA_INVALID", _RETRY_MESSAGES["SCHEMA_INVALID"])
            validated = validate_plan(
                proposal, ctx=ctx, profiles=profiles,
                authorized_period_end_overrides=authorized_period_end_overrides,
                allow_explicit_zero_risk_free=allow_explicit_zero_risk_free,
            )
        except PlanValidationError as exc:
            if plan_retry_count >= max_retries:
                raise PlanValidationError(
                    exc.code, exc.hint, plan_retry_count=plan_retry_count, feedback=exc.feedback,
                ) from None
            feedback = safe_plan_feedback(exc.code, detail=exc.feedback)
            retry_errors.append(feedback)
            plan_retry_count += 1
        else:
            return PlanningOutcome(validated, plan_retry_count, tuple(retry_errors))
