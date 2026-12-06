"""Cross-session local workspace preference memory for DataPilot."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field, StringConstraints

from agent_app.schemas.common import Contract

_NoteStr = Annotated[str, StringConstraints(min_length=1, max_length=120)]


def _clean_notes(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        item = raw.strip()
        if not item:
            continue
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


class WorkspacePreferencesInput(Contract):
    """Editable cross-session analysis preferences (zero raw data, explicitly auditable)."""

    default_unit_scale: Literal["raw", "wan"] = "raw"
    preferred_date_grain: Literal["auto", "day", "week", "month", "quarter"] = "auto"
    default_exclude_refunded: bool = False
    custom_notes: Annotated[list[_NoteStr], Field(max_length=8), AfterValidator(_clean_notes)] = Field(
        default_factory=list,
    )


class WorkspacePreferences(WorkspacePreferencesInput):
    """Stored workspace preferences returned by the API."""

    updated_at_utc: str | None = None


def preferences_to_prompt_dict(prefs: WorkspacePreferences | None) -> dict[str, Any] | None:
    """Serialize non-default preferences into a compact dict for Planner/Investigator.

    Returns ``None`` when all planning preferences are at defaults so unconfigured
    workspaces incur zero extra prompt tokens.
    """
    if prefs is None:
        return None
    payload: dict[str, Any] = {}
    if prefs.preferred_date_grain != "auto":
        payload["preferred_date_grain"] = prefs.preferred_date_grain
    if prefs.default_exclude_refunded:
        payload["default_exclude_refunded"] = True
    if prefs.custom_notes:
        payload["notes"] = list(prefs.custom_notes[:8])
    return payload or None
