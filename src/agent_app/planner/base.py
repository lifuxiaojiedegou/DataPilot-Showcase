"""Planner boundary shared by the offline provider and retry service."""

from typing import Protocol

from agent_app.schemas import Candidate, CodegenIn, HealIn, PlanDecision, PlanIn


class PlannerProvider(Protocol):
    """A planner may expose the optional accounting hooks in agent_app.budget."""

    def propose_plan(
        self, plan_in: PlanIn, *, retry_feedback: str | None = None, retry_index: int = 0,
    ) -> PlanDecision: ...


class CodegenProvider(Protocol):
    """A code generator may expose the same optional accounting hooks as a planner."""

    def generate_code(self, codegen_in: CodegenIn) -> Candidate: ...

    def heal_code(self, heal_in: HealIn) -> Candidate: ...
