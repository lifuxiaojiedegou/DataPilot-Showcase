"""Planner boundary shared by the offline provider and retry service."""

from typing import Protocol

from agent_app.budget import ModelCallMetadata, ModelStage
from agent_app.schemas import Candidate, CodegenIn, HealIn, PlanDecision, PlanIn


class PlannerProvider(Protocol):
    """Planning and the pricing metadata required before dispatch."""

    def model_metadata(self, stage: ModelStage) -> ModelCallMetadata: ...

    def propose_plan(
        self, plan_in: PlanIn, *, retry_feedback: str | None = None, retry_index: int = 0,
    ) -> PlanDecision: ...


class CodegenProvider(Protocol):
    """Code generation and repair share the same pricing metadata."""

    def model_metadata(self, stage: ModelStage) -> ModelCallMetadata: ...

    def generate_code(self, codegen_in: CodegenIn) -> Candidate: ...

    def heal_code(self, heal_in: HealIn) -> Candidate: ...
