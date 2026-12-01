"""Deterministic code generation and repair fixtures."""

from collections.abc import Sequence

from agent_app.budget import offline_model_metadata
from agent_app.schemas import Candidate, CodegenIn, HealIn


class ScriptedCodegenProvider:
    model_metadata = staticmethod(offline_model_metadata)

    def __init__(self, initial: Candidate, heals: Sequence[Candidate] = ()) -> None:
        self.initial = initial
        self.heals = tuple(heals)
        self.generate_calls: list[CodegenIn] = []
        self.heal_calls: list[HealIn] = []

    def generate_code(self, codegen_in: CodegenIn) -> Candidate:
        self.generate_calls.append(codegen_in.model_copy(deep=True))
        return self.initial.model_copy(deep=True)

    def heal_code(self, heal_in: HealIn) -> Candidate:
        index = len(self.heal_calls)
        self.heal_calls.append(heal_in.model_copy(deep=True))
        if index >= len(self.heals):
            raise ValueError("No scripted candidate for this repair")
        return self.heals[index].model_copy(deep=True)
