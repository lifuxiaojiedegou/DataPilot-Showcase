"""Versioned, SHA-256-verified offline Chroma dictionary retriever (RFC §5.3)."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .embedder import LocalLexicalEmbedder

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_INDEX_DIR = DEFAULT_ASSETS_DIR / "chroma_index"


class RagStartupError(RuntimeError):
    """Raised when offline RAG assets or persisted Chroma index fail integrity checks."""


@dataclass(frozen=True)
class RagHit:
    document_id: str
    title: str
    category: str
    text: str
    score: float

    def to_excerpt(self) -> dict[str, str]:
        summary = f"[{self.title}] {self.text}"
        return {"document_id": self.document_id, "text": summary[:512]}

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "category": self.category,
            "text": self.text,
            "score": self.score,
        }


@dataclass(frozen=True)
class DictionaryManifest:
    manifest_version: str
    model_version: str
    corpus_version: str
    index_version: str
    collection_name: str
    embedding_dim: int
    document_count: int
    corpus_sha256: str
    model_sha256: str
    index_fingerprint: str


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_index_fingerprint(
    *,
    model_version: str,
    corpus_version: str,
    index_version: str,
    corpus_sha256: str,
    model_sha256: str,
    document_count: int,
) -> str:
    payload = json.dumps(
        {
            "model_version": model_version,
            "corpus_version": corpus_version,
            "index_version": index_version,
            "corpus_sha256": corpus_sha256,
            "model_sha256": model_sha256,
            "document_count": document_count,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_manifest(assets_dir: Path) -> DictionaryManifest:
    manifest_path = assets_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RagStartupError(f"Offline RAG manifest is missing: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        return DictionaryManifest(
            manifest_version=str(raw["manifest_version"]),
            model_version=str(raw["model_version"]),
            corpus_version=str(raw["corpus_version"]),
            index_version=str(raw["index_version"]),
            collection_name=str(raw["collection_name"]),
            embedding_dim=int(raw["embedding_dim"]),
            document_count=int(raw["document_count"]),
            corpus_sha256=str(raw["corpus_sha256"]),
            model_sha256=str(raw["model_sha256"]),
            index_fingerprint=str(raw["index_fingerprint"]),
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise RagStartupError("Offline RAG manifest is invalid or unreadable") from exc


def _verify_assets(assets_dir: Path) -> tuple[DictionaryManifest, LocalLexicalEmbedder, list[dict[str, str]]]:
    manifest = _load_manifest(assets_dir)
    corpus_path = assets_dir / "corpus.json"
    model_path = assets_dir / "vocab_model.json"
    if not corpus_path.is_file() or not model_path.is_file():
        raise RagStartupError("Offline RAG corpus or local embedding model file is missing")

    actual_corpus_sha = _file_sha256(corpus_path)
    actual_model_sha = _file_sha256(model_path)
    if actual_corpus_sha != manifest.corpus_sha256:
        raise RagStartupError("Offline RAG corpus SHA-256 does not match manifest")
    if actual_model_sha != manifest.model_sha256:
        raise RagStartupError("Offline RAG local embedding model SHA-256 does not match manifest")

    try:
        embedder = LocalLexicalEmbedder.from_file(model_path)
        corpus_raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    except (ValueError, KeyError, OSError) as exc:
        raise RagStartupError("Offline RAG model or corpus JSON is corrupt") from exc

    if embedder.model_version != manifest.model_version or embedder.dim != manifest.embedding_dim:
        raise RagStartupError("Offline RAG embedding model version or dimension disagrees with manifest")
    if not isinstance(corpus_raw, dict) or str(corpus_raw.get("corpus_version")) != manifest.corpus_version:
        raise RagStartupError("Offline RAG corpus version disagrees with manifest")
    docs = corpus_raw.get("documents")
    if not isinstance(docs, list) or len(docs) != manifest.document_count:
        raise RagStartupError("Offline RAG document count disagrees with manifest")

    expected_fp = _compute_index_fingerprint(
        model_version=manifest.model_version,
        corpus_version=manifest.corpus_version,
        index_version=manifest.index_version,
        corpus_sha256=actual_corpus_sha,
        model_sha256=actual_model_sha,
        document_count=len(docs),
    )
    if expected_fp != manifest.index_fingerprint:
        raise RagStartupError("Offline RAG manifest index_fingerprint mismatch")
    return manifest, embedder, docs


def build_dictionary_index(
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    *,
    collection_name: str = "agent_research_dictionary_v1",
    index_version: str = "chroma_idx_v1",
) -> DictionaryManifest:
    """Build deterministic Chroma PersistentClient index & pinned manifest from local corpus/model."""
    import chromadb
    from chromadb.config import Settings

    corpus_path = assets_dir / "corpus.json"
    model_path = assets_dir / "vocab_model.json"
    if not corpus_path.is_file() or not model_path.is_file():
        raise RagStartupError("Cannot build index: corpus.json or vocab_model.json is missing")

    embedder = LocalLexicalEmbedder.from_file(model_path)
    corpus_raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    corpus_version = str(corpus_raw["corpus_version"])
    docs = list(corpus_raw["documents"])
    corpus_sha = _file_sha256(corpus_path)
    model_sha = _file_sha256(model_path)
    fingerprint = _compute_index_fingerprint(
        model_version=embedder.model_version,
        corpus_version=corpus_version,
        index_version=index_version,
        corpus_sha256=corpus_sha,
        model_sha256=model_sha,
        document_count=len(docs),
    )

    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(index_dir),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.create_collection(
        name=collection_name,
        embedding_function=None,
        metadata={
            "hnsw:space": "cosine",
            "index_fingerprint": fingerprint,
            "model_version": embedder.model_version,
            "corpus_version": corpus_version,
            "index_version": index_version,
        },
    )
    ids = [str(doc["document_id"]) for doc in docs]
    texts = [str(doc["text"]) for doc in docs]
    embed_inputs = [
        f"{doc['title']} {' '.join(doc.get('keywords', []))} {doc['text']}"
        for doc in docs
    ]
    embeddings = embedder.embed_many(embed_inputs)
    metadatas = [
        {"title": str(doc["title"]), "category": str(doc["category"]), "document_id": str(doc["document_id"])}
        for doc in docs
    ]
    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    manifest = DictionaryManifest(
        manifest_version="rag_manifest_v1",
        model_version=embedder.model_version,
        corpus_version=corpus_version,
        index_version=index_version,
        collection_name=collection_name,
        embedding_dim=embedder.dim,
        document_count=len(docs),
        corpus_sha256=corpus_sha,
        model_sha256=model_sha,
        index_fingerprint=fingerprint,
    )
    (assets_dir / "manifest.json").write_text(
        json.dumps(manifest.__dict__, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


class DictionaryRetriever:
    """Fail-closed offline Chroma retriever using explicit local query_embeddings."""

    def __init__(
        self,
        *,
        manifest: DictionaryManifest,
        embedder: LocalLexicalEmbedder,
        client: Any,
        collection: Any,
        documents: list[dict[str, str]],
    ) -> None:
        self.manifest = manifest
        self.embedder = embedder
        self._client = client
        self._collection = collection
        self._documents = tuple(documents)

    @classmethod
    def load(
        cls,
        assets_dir: Path = DEFAULT_ASSETS_DIR,
        index_dir: Path = DEFAULT_INDEX_DIR,
    ) -> "DictionaryRetriever":
        manifest, embedder, docs = _verify_assets(assets_dir)
        sqlite_index = index_dir / "chroma.sqlite3"
        if not index_dir.is_dir() or not sqlite_index.is_file():
            raise RagStartupError(f"Offline Chroma index is missing: {index_dir}")

        import chromadb
        from chromadb.config import Settings

        try:
            client = chromadb.PersistentClient(
                path=str(index_dir),
                settings=Settings(anonymized_telemetry=False),
            )
            collection = client.get_collection(
                name=manifest.collection_name,
                embedding_function=None,
            )
        except Exception as exc:
            raise RagStartupError("Failed to open persisted offline Chroma collection") from exc

        meta = collection.metadata or {}
        if (
            meta.get("index_fingerprint") != manifest.index_fingerprint
            or meta.get("model_version") != manifest.model_version
            or meta.get("corpus_version") != manifest.corpus_version
            or meta.get("index_version") != manifest.index_version
        ):
            raise RagStartupError("Persisted Chroma collection metadata does not match manifest")
        if collection.count() != manifest.document_count:
            raise RagStartupError("Persisted Chroma collection document count does not match manifest")

        return cls(
            manifest=manifest,
            embedder=embedder,
            client=client,
            collection=collection,
            documents=docs,
        )

    def list_documents(self) -> list[dict[str, str]]:
        return [
            {
                "document_id": str(doc["document_id"]),
                "title": str(doc["title"]),
                "category": str(doc["category"]),
                "text": str(doc["text"]),
            }
            for doc in self._documents
        ]

    def retrieve(self, question: str, *, top_k: int = 3) -> list[RagHit]:
        if not question.strip() or top_k <= 0:
            return []
        limit = min(top_k, self.manifest.document_count, 8)
        query_vec = self.embedder.embed(question)
        result = self._collection.query(
            query_embeddings=[query_vec],
            n_results=limit,
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        hits: list[RagHit] = []
        for doc_id, text, meta, dist in zip(ids, docs, metas, distances):
            # Cosine distance in Chroma is 1 - cosine_similarity
            score = round(max(0.0, 1.0 - float(dist)), 4)
            hits.append(
                RagHit(
                    document_id=str(doc_id),
                    title=str((meta or {}).get("title", doc_id)),
                    category=str((meta or {}).get("category", "dictionary")),
                    text=str(text)[:460],
                    score=score,
                )
            )
        return hits
