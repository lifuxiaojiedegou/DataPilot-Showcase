"""Lightweight local-first Semantic Layer for auditable business metric definitions."""

from .catalog import (
    BUILTIN_PRESET_PACKS,
    build_semantic_excerpts,
    get_preset_pack,
    list_preset_packs,
    match_semantic_metrics,
    merge_rag_excerpts,
)
from .preferences import (
    WorkspacePreferences,
    WorkspacePreferencesInput,
    preferences_to_prompt_dict,
)
from .schemas import (
    MetricDefinition,
    MetricDefinitionInput,
    MetricIdStr,
    SemanticPresetPack,
    metric_to_rag_excerpt,
    semantic_source_id,
)

__all__ = [
    "BUILTIN_PRESET_PACKS",
    "MetricDefinition",
    "MetricDefinitionInput",
    "MetricIdStr",
    "SemanticPresetPack",
    "WorkspacePreferences",
    "WorkspacePreferencesInput",
    "build_semantic_excerpts",
    "get_preset_pack",
    "list_preset_packs",
    "match_semantic_metrics",
    "merge_rag_excerpts",
    "metric_to_rag_excerpt",
    "preferences_to_prompt_dict",
    "semantic_source_id",
]
