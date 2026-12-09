"""Standard OpenAI-compatible Tool Calling definitions and adapters for DataPilot.

Centralizes the tool schemas used by both the single-turn planner and the Phase 2
multi-step investigator so internal orchestration speaks a clean, strongly typed
tool contract (which also maps directly onto future MCP tool exposure).
"""

from __future__ import annotations

import json
from typing import Any

from .client import LlmOutputTruncatedError, LlmResponseFormatError, ToolCall


def build_planner_tools(*, allow_python: bool = False, allow_refine: bool = False) -> list[dict[str, Any]]:
    """Build compact OpenAI-compatible function tool definitions for single-turn planning."""
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "run_dsl_query",
                "description": (
                    "Execute a deterministic audited DSL query (filters, date_trunc by week/month/quarter/year, "
                    "group_by, aggregations, sorting, charts, or registered financial metrics)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "steps": {"type": "array", "items": {"type": "object"}, "description": "Ordered DSL steps."},
                        "result": {"type": "object", "description": "Output specification (scalar, table, or chart)."},
                        "boundary": {
                            "type": "object",
                            "description": (
                                "Optional boundary rule (omit if not needed; e.g. empty_rows, "
                                "zero_average_equity, or no_filing_at_cutoff)."
                            ),
                        },
                    },
                    "required": ["steps", "result"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ask_clarification",
                "description": (
                    "Return a terminal boundary decision: refuse unsupported/missing-field requests, "
                    "or ask for clarification on ambiguous metrics/columns/dates."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "decision": {
                            "type": "object",
                            "description": "BoundaryPair with exact keys {status, reason_code}.",
                        },
                        "detail_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Referenced missing/ambiguous field or basis IDs (empty list if none).",
                        },
                        "clarification_options": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "Optional 2..4 clarification choices when status is clarification with 1 detail_id.",
                        },
                    },
                    "required": ["decision", "detail_ids"],
                },
            },
        },
    ]
    if allow_python:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "propose_python_analysis",
                    "description": (
                        "Propose an audited sandbox Python analysis when the requested calculation "
                        "cannot be expressed in DSL (e.g. percentage shares, gross margin, refund rate, "
                        "ratios, YoY/MoM growth, custom derived columns)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "goal": {"type": "string"},
                            "outside_dsl_reason": {"type": "string"},
                            "approval_id": {"type": "string"},
                            "result": {"type": "object"},
                            "basis_card": {"type": "object"},
                            "invariants": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["goal", "outside_dsl_reason", "approval_id", "result", "basis_card", "invariants"],
                    },
                },
            }
        )
    if allow_refine:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "refine_filter",
                    "description": "Narrow the preceding verified analysis by filtering one text column.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "column_id": {"type": "string", "description": "Listed text column ID (e.g. c02)."},
                        },
                        "required": ["column_id"],
                    },
                },
            }
        )
    return tools


def build_investigator_tools(*, allow_python: bool = False) -> list[dict[str, Any]]:
    """Build OpenAI-compatible function tool definitions for Phase 2 multi-step investigation."""
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "run_dsl_step",
                "description": (
                    "Execute one deterministic verified DSL query step inside the locked sandbox. "
                    "Prefer this tool whenever filter/date_trunc/sum/avg/count/min/max/group_by suffices."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Short Chinese step title (<=20 chars)."},
                        "rationale": {"type": "string", "description": "Why this step tests a hypothesis."},
                        "plan": {
                            "type": "object",
                            "description": "Complete DSL plan object with route='dsl', steps, result (and optional boundary).",
                        },
                    },
                    "required": ["title", "rationale", "plan"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "conclude_investigation",
                "description": (
                    "Finish the investigation after >=1 verified step and synthesize a grounded "
                    "Chinese executive conclusion citing exact verified step numbers."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "headline": {"type": "string", "description": "Concise Chinese executive headline."},
                        "summary": {"type": "string", "description": "Natural Chinese business analysis paragraph."},
                        "findings": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "claim": {"type": "string"},
                                    "evidence_steps": {"type": "array", "items": {"type": "integer"}},
                                },
                                "required": ["claim", "evidence_steps"],
                            },
                        },
                        "recommendations": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "2-4 actionable Chinese business recommendations grounded in verified findings "
                                "(prefer qualitative actions or verbatim verified figures; never invent numbers)."
                            ),
                        },
                        "caveats": {"type": "array", "items": {"type": "string"}},
                        "next_questions": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["headline", "summary", "findings", "recommendations"],
                },
            },
        },
    ]
    if allow_python:
        tools.insert(
            1,
            {
                "type": "function",
                "function": {
                    "name": "run_python_step",
                    "description": (
                        "Execute one audited sandbox Python step ONLY when a step genuinely needs "
                        "calculations outside DSL (e.g. gross margin %, refund rate %, category share %, "
                        "derived ratios or multi-metric formulas). Prefer run_dsl_step for simple sums/counts."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "Short Chinese step title (<=20 chars)."},
                            "rationale": {"type": "string", "description": "Why sandbox Python is needed here."},
                            "intent": {
                                "type": "object",
                                "description": (
                                    "Complete PythonIntent dict with route='python', goal, outside_dsl_reason, "
                                    "approval_id, result (kind scalar or table), basis_card, invariants."
                                ),
                            },
                        },
                        "required": ["title", "rationale", "intent"],
                    },
                },
            },
        )
    return tools


def _parse_tool_args(call: ToolCall, *, finish_reason: str | None = None) -> dict[str, Any]:
    try:
        return call.arguments_object()
    except LlmResponseFormatError:
        if finish_reason == "length":
            raise LlmOutputTruncatedError("Model hit output limit before completing tool arguments") from None
        raise


def tool_call_to_plan_payload(call: ToolCall, *, finish_reason: str | None = None) -> dict[str, Any]:
    """Convert a planner ToolCall into the canonical PlanDecision raw dict."""
    args = _parse_tool_args(call, finish_reason=finish_reason)
    if call.name == "run_dsl_query":
        inner = args.get("plan") if isinstance(args.get("plan"), dict) and "steps" not in args else args
        cleaned = {k: v for k, v in inner.items() if k != "basis_card"}
        return {**cleaned, "route": "dsl"}
    if call.name == "propose_python_analysis":
        inner = args.get("intent") if isinstance(args.get("intent"), dict) and "result" not in args else args
        return {**inner, "route": "python"}
    if call.name == "ask_clarification":
        cleaned = {k: v for k, v in args.items() if k not in {"basis_card", "options"}}
        if "options" in args and "clarification_options" not in cleaned and args["options"]:
            cleaned["clarification_options"] = args["options"]
        raw_decision = cleaned.get("decision")
        if isinstance(raw_decision, dict):
            cleaned["decision"] = {
                k: v for k, v in raw_decision.items() if k in {"status", "reason_code"}
            }
        cleaned.setdefault("detail_ids", [])
        return {**cleaned, "route": "decision"}
    if call.name == "refine_filter":
        return {**args, "route": "refine"}
    raise LlmResponseFormatError(f"Unsupported planner tool call: {call.name}")


def tool_call_to_investigator_action(call: ToolCall, *, finish_reason: str | None = None) -> dict[str, Any]:
    """Convert an investigator ToolCall into the canonical step/conclude action dict."""
    args = _parse_tool_args(call, finish_reason=finish_reason)
    if call.name == "run_dsl_step":
        plan = args.get("plan")
        if not isinstance(plan, dict) and "steps" in args and "result" in args:
            plan = {
                "route": "dsl",
                "steps": args.get("steps"),
                "result": args.get("result"),
                **({"boundary": args["boundary"]} if "boundary" in args else {}),
            }
        elif isinstance(plan, dict) and "basis_card" in plan:
            plan = {k: v for k, v in plan.items() if k != "basis_card"}
        return {
            "action": "query",
            "route": "dsl",
            "title": args.get("title"),
            "rationale": args.get("rationale"),
            "plan": plan,
            "_tool_call_id": call.id,
            "_tool_name": call.name,
        }
    if call.name == "run_python_step":
        intent = args.get("intent")
        if not isinstance(intent, dict) and "result" in args and "goal" in args:
            intent = {
                "route": "python",
                "goal": args.get("goal"),
                "outside_dsl_reason": args.get("outside_dsl_reason"),
                "approval_id": args.get("approval_id"),
                "result": args.get("result"),
                "basis_card": args.get("basis_card") or {},
                "invariants": args.get("invariants") or ["finite_numbers"],
            }
        return {
            "action": "python",
            "route": "python",
            "title": args.get("title"),
            "rationale": args.get("rationale"),
            "intent": intent,
            "_tool_call_id": call.id,
            "_tool_name": call.name,
        }
    if call.name == "conclude_investigation":
        return {
            "action": "conclude",
            **args,
            "_tool_call_id": call.id,
            "_tool_name": call.name,
        }
    raise LlmResponseFormatError(f"Unsupported investigator tool call: {call.name}")


def format_assistant_tool_call_message(
    call_id: str, tool_name: str, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Build an OpenAI-standard assistant message recording one tool call."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
                },
            }
        ],
    }


def format_tool_result_message(call_id: str, content: str) -> dict[str, Any]:
    """Build an OpenAI-standard tool observation message linked by tool_call_id."""
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": content,
    }
