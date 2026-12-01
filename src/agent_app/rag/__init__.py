"""Offline local Chroma business & financial dictionary RAG (M4 Step 3)."""

from .dictionary import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_INDEX_DIR,
    DictionaryManifest,
    DictionaryRetriever,
    RagHit,
    RagStartupError,
    build_dictionary_index,
)
from .embedder import LocalLexicalEmbedder

__all__ = [
    "DEFAULT_ASSETS_DIR",
    "DEFAULT_INDEX_DIR",
    "DictionaryManifest",
    "DictionaryRetriever",
    "LocalLexicalEmbedder",
    "RagHit",
    "RagStartupError",
    "build_dictionary_index",
]
