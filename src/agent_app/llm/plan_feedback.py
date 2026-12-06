"""Translate a provider's schema error into feedback safe to send on retry."""

from functools import cache

from pydantic import TypeAdapter, ValidationError

from agent_app.dsl.validator import PlanFeedbackDetail, PlanValidationError
from agent_app.interactive.schemas import ClarificationOption
from agent_app.planner.service import safe_plan_feedback
from agent_app.schemas import PlanOut, PythonIntent, TerminalDecision
from agent_app.schemas.plan import TableOverview


def schema_error(reason: str, location: str, hint: str) -> PlanValidationError:
    detail = PlanFeedbackDetail(reason, location, hint)
    return PlanValidationError("SCHEMA_INVALID", safe_plan_feedback("SCHEMA_INVALID", detail=detail), feedback=detail)


@cache
def _schema(route: str) -> dict:
    if route == "clarification_options":
        return TypeAdapter(list[ClarificationOption]).json_schema()
    return {
        "dsl": PlanOut, "python": PythonIntent, "decision": TerminalDecision, "table_overview": TableOverview,
    }[route].model_json_schema()


def _branches(node: dict, definitions: dict):
    if "$ref" in node:
        yield from _branches(definitions[node["$ref"].rsplit("/", 1)[-1]], definitions)
    elif "anyOf" in node:
        for branch in node["anyOf"]:
            yield from _branches(branch, definitions)
    else:
        yield node


def validation_feedback(exc: ValidationError, route: str) -> PlanValidationError:
    error = exc.errors(include_url=False, include_context=False, include_input=False)[0]
    kind = error["type"]
    location = "clarification_options" if route == "clarification_options" else ""
    document = _schema(route)
    definitions = document.get("$defs", {})
    nodes = list(_branches(document, definitions))
    # Reconstruct the path from schema keys. Untrusted extra keys (including
    # dataset labels) and Pydantic's synthetic union branch labels stay private.
    for part in error["loc"]:
        children = []
        for node in nodes:
            child = node.get("items") if isinstance(part, int) else node.get("properties", {}).get(part)
            if child is not None:
                children.extend(_branches(child, definitions))
        if not children:
            if kind == "extra_forbidden":
                location += ".<extra>" if location else "<extra>"
            break
        location += f"[{part}]" if isinstance(part, int) else ("." if location else "") + part
        nodes = children
    location = location or "$"
    if kind == "literal_error":
        choices = [str(choice) for node in nodes for choice in node.get("enum", [node["const"]] if "const" in node else [])]
        hint = "Allowed: " + "|".join(choices) if choices else "Use a schema-listed value."
        return schema_error("invalid_enum", location, hint)
    if kind == "missing":
        return schema_error("missing_field", location, "Supply the required field.")
    if kind == "extra_forbidden":
        return schema_error("unknown_field", location, "Remove the unlisted field.")
    if kind.endswith(("_type", "_parsing")):
        return schema_error("wrong_type", location, "Use the declared JSON type.")
    if kind in {"too_short", "too_long", "string_too_short", "string_too_long"}:
        return schema_error("length_out_of_range", location, "Use a length within the schema bounds.")
    return schema_error("schema_violation", location, "Check the schema constraints here.")
