"""Versioned, SHA-256-verified offline Chroma dictionary retriever (RFC §5.3)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from weakref import finalize

from .embedder import LocalLexicalEmbedder

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_INDEX_DIR = DEFAULT_ASSETS_DIR / "chroma_index"
_MANIFEST_VERSION = "rag_manifest_v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class RagStartupError(RuntimeError):
    """Raised when offline RAG assets or persisted Chroma index fail integrity checks."""


class RagQueryError(RuntimeError):
    """Raised when a dictionary query fails or disagrees with the verified corpus."""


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
    index_files: dict[str, str]


def _file_sha256(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        raise RagStartupError(f"Cannot hash offline RAG file: {path}") from exc


def _index_file_hashes(index_dir: Path) -> dict[str, str]:
    if index_dir.is_symlink() or not index_dir.is_dir():
        raise RagStartupError(f"Offline Chroma index is missing or invalid: {index_dir}")

    def raise_walk_error(exc: OSError) -> None:
        raise exc

    hashes = {}
    for directory, subdirectories, filenames in os.walk(index_dir, onerror=raise_walk_error):
        parent = Path(directory)
        for name in subdirectories:
            if (parent / name).is_symlink():
                raise RagStartupError(f"Unexpected symlink in offline Chroma index: {parent / name}")
        for name in filenames:
            path = parent / name
            if path.is_symlink() or not path.is_file():
                raise RagStartupError(f"Invalid offline Chroma index file: {path}")
            hashes[path.relative_to(index_dir).as_posix()] = _file_sha256(path)
    return hashes


def _verify_index_files(index_dir: Path, expected: dict[str, str]) -> None:
    actual = _index_file_hashes(index_dir)
    if expected.keys() != actual.keys():
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        raise RagStartupError(f"Offline Chroma index file set mismatch (missing: {missing}, extra: {extra})")
    for name, digest in expected.items():
        if actual[name] != digest:
            raise RagStartupError(f"Offline Chroma index SHA-256 does not match manifest: {name}")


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
    try:
        if not manifest_path.is_file():
            raise RagStartupError(f"Offline RAG manifest is missing: {manifest_path}")
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("manifest must be an object")
        if raw["manifest_version"] != _MANIFEST_VERSION:
            raise ValueError("unsupported manifest_version")
        for field in ("model_version", "corpus_version", "index_version", "collection_name"):
            value = raw[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"invalid {field}")
        for field, upper in (("embedding_dim", 4096), ("document_count", 10000)):
            value = raw[field]
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= upper:
                raise ValueError(f"invalid {field}")
        for field in ("corpus_sha256", "model_sha256", "index_fingerprint"):
            value = raw[field]
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                raise ValueError(f"invalid {field}")
        index_files = raw["index_files"]
        if not isinstance(index_files, dict) or "chroma.sqlite3" not in index_files:
            raise ValueError("invalid index_files")
        for name, digest in index_files.items():
            if (
                not isinstance(name, str)
                or any(char in name for char in ("\\", ":", "\x00"))
                or any(part in ("", ".", "..") for part in name.split("/"))
                or not isinstance(digest, str)
                or not _SHA256.fullmatch(digest)
            ):
                raise ValueError("invalid index_files entry")
        return DictionaryManifest(**raw)
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        raise RagStartupError(f"Offline RAG manifest is invalid or unreadable: {exc}") from exc


def _verify_assets(assets_dir: Path) -> tuple[DictionaryManifest, LocalLexicalEmbedder, dict[str, dict[str, str]]]:
    manifest = _load_manifest(assets_dir)
    corpus_path = assets_dir / "corpus.json"
    model_path = assets_dir / "vocab_model.json"
    if not corpus_path.is_file() or not model_path.is_file():
        raise RagStartupError("Offline RAG corpus or local embedding model file is missing")

    corpus_bytes = corpus_path.read_bytes()
    model_bytes = model_path.read_bytes()
    actual_corpus_sha = hashlib.sha256(corpus_bytes).hexdigest()
    actual_model_sha = hashlib.sha256(model_bytes).hexdigest()
    if actual_corpus_sha != manifest.corpus_sha256:
        raise RagStartupError("Offline RAG corpus SHA-256 does not match manifest")
    if actual_model_sha != manifest.model_sha256:
        raise RagStartupError("Offline RAG local embedding model SHA-256 does not match manifest")

    try:
        embedder = LocalLexicalEmbedder(json.loads(model_bytes.decode("utf-8")))
        corpus_raw = json.loads(corpus_bytes.decode("utf-8"))
    except (ValueError, KeyError, OSError, TypeError, OverflowError) as exc:
        raise RagStartupError("Offline RAG model or corpus JSON is corrupt") from exc

    if embedder.model_version != manifest.model_version or embedder.dim != manifest.embedding_dim:
        raise RagStartupError("Offline RAG embedding model version or dimension disagrees with manifest")
    if not isinstance(corpus_raw, dict) or corpus_raw.get("corpus_version") != manifest.corpus_version:
        raise RagStartupError("Offline RAG corpus version disagrees with manifest")
    docs = corpus_raw.get("documents")
    if not isinstance(docs, list) or len(docs) != manifest.document_count:
        raise RagStartupError("Offline RAG document count disagrees with manifest")
    documents = {}
    fields = ("document_id", "title", "category", "text")
    for doc in docs:
        if not isinstance(doc, dict) or any(
            not isinstance(doc.get(field), str) or not doc[field].strip() for field in fields
        ):
            raise RagStartupError("Offline RAG corpus contains an invalid document")
        doc_id = doc["document_id"]
        if doc_id in documents:
            raise RagStartupError(f"Duplicate offline RAG corpus document: {doc_id}")
        documents[doc_id] = {field: doc[field] for field in fields}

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
    return manifest, embedder, documents


def _verify_record(
    documents: dict[str, dict[str, str]],
    doc_id: str,
    text: str | None,
    metadata: dict[str, Any] | None,
) -> dict[str, str]:
    doc = documents.get(doc_id)
    if doc is None or text != doc["text"] or metadata is None or any(
        metadata.get(field) != doc[field] for field in ("document_id", "title", "category")
    ):
        raise ValueError(f"Persisted Chroma document does not match corpus: {doc_id}")
    return doc


def _import_chromadb():
    """Import chromadb without triggering pydantic-settings .env auto-loading from cwd."""
    from pydantic_settings.sources.providers.dotenv import DotEnvSettingsSource

    original_read = DotEnvSettingsSource._read_env_files

    def _guarded_read(self):
        if getattr(self.settings_cls, "__module__", "").startswith("chromadb."):
            return {}
        return original_read(self)

    DotEnvSettingsSource._read_env_files = _guarded_read
    try:
        import chromadb
        from chromadb.config import Settings
    finally:
        DotEnvSettingsSource._read_env_files = original_read
    Settings.model_config["env_file"] = None
    return chromadb, Settings


def build_dictionary_index(
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    *,
    collection_name: str = "agent_research_dictionary_v1",
    index_version: str = "chroma_idx_v1",
) -> DictionaryManifest:
    """Build a Chroma index and pinned manifest from the local corpus and model."""
    chromadb, Settings = _import_chromadb()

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
    with chromadb.PersistentClient(
        path=str(index_dir),
        settings=Settings(anonymized_telemetry=False, _env_file=None),
    ) as client:
        collection = client.create_collection(
            name=collection_name,
            embedding_function=None,
            # The default sync threshold exceeds the size of the bundled corpus.
            configuration={"hnsw": {"space": "cosine", "sync_threshold": 1, "batch_size": 1}},
            metadata={
                "index_fingerprint": fingerprint,
                "model_version": embedder.model_version,
                "corpus_version": corpus_version,
                "index_version": index_version,
            },
        )
        collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    manifest = DictionaryManifest(
        manifest_version=_MANIFEST_VERSION,
        model_version=embedder.model_version,
        corpus_version=corpus_version,
        index_version=index_version,
        collection_name=collection_name,
        embedding_dim=embedder.dim,
        document_count=len(docs),
        corpus_sha256=corpus_sha,
        model_sha256=model_sha,
        index_fingerprint=fingerprint,
        index_files=_index_file_hashes(index_dir),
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
        collection: Any,
        documents: dict[str, dict[str, str]],
        resources: ExitStack,
    ) -> None:
        self.manifest = manifest
        self.embedder = embedder
        self._collection = collection
        self._documents = documents
        self._cleanup = finalize(self, resources.close)

    @classmethod
    def load(
        cls,
        assets_dir: Path = DEFAULT_ASSETS_DIR,
        index_dir: Path = DEFAULT_INDEX_DIR,
        *,
        runtime_index_dir: Path | None = None,
    ) -> "DictionaryRetriever":
        try:
            manifest, embedder, documents = _verify_assets(assets_dir)
            _verify_index_files(index_dir, manifest.index_files)

            chromadb, Settings = _import_chromadb()

            if runtime_index_dir is not None:
                runtime_index_dir = runtime_index_dir.resolve()
                if runtime_index_dir.is_relative_to(index_dir.resolve()):
                    raise RagStartupError("Offline Chroma runtime directory must be outside the source index")
                runtime_index_dir.mkdir(parents=True, exist_ok=True)

            with ExitStack() as resources:
                # A private copy keeps independent clients from sharing writable Chroma files.
                working_index = Path(
                    resources.enter_context(TemporaryDirectory(prefix="rag-index-", dir=runtime_index_dir))
                )
                for name in manifest.index_files:
                    target = working_index / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(index_dir / name, target)
                _verify_index_files(working_index, manifest.index_files)

                client = resources.enter_context(
                    chromadb.PersistentClient(
                        path=str(working_index),
                        settings=Settings(anonymized_telemetry=False, _env_file=None),
                    )
                )
                collection = client.get_collection(
                    name=manifest.collection_name,
                    embedding_function=None,
                )
                meta = collection.metadata or {}
                if any(
                    meta.get(field) != getattr(manifest, field)
                    for field in ("index_fingerprint", "model_version", "corpus_version", "index_version")
                ):
                    raise RagStartupError("Persisted Chroma collection metadata does not match manifest")
                records = collection.get(include=["documents", "metadatas"])
                ids = records["ids"]
                if len(ids) != manifest.document_count or set(ids) != documents.keys():
                    raise RagStartupError("Persisted Chroma collection document IDs do not match corpus")
                for doc_id, text, metadata in zip(ids, records["documents"], records["metadatas"], strict=True):
                    _verify_record(documents, doc_id, text, metadata)
                return cls(
                    manifest=manifest,
                    embedder=embedder,
                    collection=collection,
                    documents=documents,
                    resources=resources.pop_all(),
                )
        except RagStartupError:
            raise
        except Exception as exc:
            raise RagStartupError(f"Failed to load offline Chroma dictionary: {exc}") from exc

    def close(self) -> None:
        self._cleanup()

    def list_documents(self) -> list[dict[str, str]]:
        return [doc.copy() for doc in self._documents.values()]

    def retrieve(self, question: str, *, top_k: int = 3) -> list[RagHit]:
        if not question.strip() or top_k <= 0:
            return []
        limit = min(top_k, self.manifest.document_count, 8)
        try:
            query_vec = self.embedder.embed(question)
            if not any(query_vec):
                return []
            result = self._collection.query(
                query_embeddings=[query_vec],
                n_results=limit,
                include=["documents", "metadatas", "distances"],
            )
            ids = result["ids"][0]
            docs = result["documents"][0]
            metas = result["metadatas"][0]
            distances = result["distances"][0]
            hits = []
            for doc_id, text, metadata, distance in zip(ids, docs, metas, distances, strict=True):
                doc = _verify_record(self._documents, doc_id, text, metadata)
                # Chroma cosine distance is 1 - cosine similarity.
                score = round(1.0 - float(distance), 4)
                if not math.isfinite(score):
                    raise ValueError("Non-finite Chroma query score")
                if score > 0.0:
                    hits.append(
                        RagHit(
                            document_id=doc_id,
                            title=doc["title"],
                            category=doc["category"],
                            text=doc["text"][:460],
                            score=score,
                        )
                    )
            return hits
        except Exception as exc:
            raise RagQueryError("Offline Chroma dictionary query failed") from exc
