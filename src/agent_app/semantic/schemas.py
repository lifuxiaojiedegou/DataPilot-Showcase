"""Pydantic contracts for the lightweight local-first Semantic Layer."""

from __future__ import annotations

from typing import Annotated, Literal
from unicodedata import normalize

from pydantic import AfterValidator, Field, StringConstraints

from agent_app.schemas.common import Contract

MetricIdStr = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9._-]{0,63}$")]
_ShortLabel = Annotated[str, StringConstraints(min_length=1, max_length=64)]


def _nonblank(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Value must not be blank")
    return cleaned


def _clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _clean_aliases(values: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in values:
        item = raw.strip()
        if not item:
            continue
        key = normalize("NFKC", item).casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned


class MetricDefinitionInput(Contract):
    """Mutable payload for creating or updating one session business metric."""

    name: Annotated[_ShortLabel, AfterValidator(_nonblank)]
    aliases: Annotated[list[_ShortLabel], Field(max_length=12), AfterValidator(_clean_aliases)] = Field(
        default_factory=list,
    )
    formula: Annotated[str, StringConstraints(min_length=1, max_length=256), AfterValidator(_nonblank)]
    filters_hint: Annotated[str, StringConstraints(max_length=160), AfterValidator(_clean_optional)] | None = None
    recommended_route: Literal["auto", "dsl", "python"] = "auto"
    unit: Annotated[str, StringConstraints(max_length=24), AfterValidator(_clean_optional)] | None = None
    notes: Annotated[str, StringConstraints(max_length=240), AfterValidator(_clean_optional)] | None = None


class MetricDefinition(MetricDefinitionInput):
    """Canonical stored metric definition inside the semantic layer."""

    metric_id: MetricIdStr
    scope: Literal["builtin", "session"] = "session"
    updated_at_utc: str | None = None


class SemanticPresetPack(Contract):
    """Curated set of business metrics that users can import into a session in one click."""

    pack_id: MetricIdStr
    title: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    description: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    metrics: Annotated[list[MetricDefinition], Field(min_length=1, max_length=16)]


def semantic_source_id(metric_id: str) -> str:
    """Canonical BasisCard.rag_sources identifier for a semantic metric."""
    return f"semantic:{metric_id}"


def metric_to_rag_excerpt(metric: MetricDefinition) -> dict[str, str]:
    """Serialize a metric definition into a compact RagExcerpt dict (<=512 chars)."""
    parts = [f"业务指标[{metric.name}]"]
    if metric.aliases:
        parts.append(f"别名={'/'.join(metric.aliases[:4])}")
    parts.append(f"公式={metric.formula}")
    if metric.filters_hint:
        parts.append(f"口径筛选={metric.filters_hint}")
    if metric.unit:
        parts.append(f"单位={metric.unit}")
    if metric.recommended_route != "auto":
        parts.append(f"建议路径={metric.recommended_route}")
    if metric.notes:
        parts.append(f"说明={metric.notes}")
    text = "；".join(parts)
    if len(text) > 512:
        text = text[:509].rstrip() + "..."
    return {"document_id": semantic_source_id(metric.metric_id), "text": text}
