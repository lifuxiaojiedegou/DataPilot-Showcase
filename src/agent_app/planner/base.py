"""Planner boundary shared by the offline provider and retry service."""

from typing import Protocol

from agent_app.schemas import PlanDecision, PlanIn


class PlannerProvider(Protocol):
    def propose_plan(
        self, plan_in: PlanIn, *, retry_feedback: str | None = None, retry_index: int = 0,
    ) -> PlanDecision: ...
