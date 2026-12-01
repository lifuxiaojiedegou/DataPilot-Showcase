"""Deterministic offline lexical/n-gram projection embedder (zero network, SHA-256 locked)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from unicodedata import normalize

_ASCII_WORD = re.compile(r"[a-z0-9_]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


class LocalLexicalEmbedder:
    """Pure-Python deterministic embedding model backed by a pinned JSON vocabulary spec."""

    def __init__(self, spec: dict[str, object]) -> None:
        self.model_version = str(spec["model_version"])
        self.dim = int(spec["dim"])
        self.hash_offset = int(spec["hash_offset"])
        self.seed = str(spec["seed"])
        self.concept_weight = float(spec.get("concept_weight", 3.0))
        self.bigram_weight = float(spec.get("bigram_weight", 1.2))
        self.token_weight = float(spec.get("token_weight", 1.0))
        if self.dim < 32 or not (0 <= self.hash_offset < self.dim):
            raise ValueError("Invalid local embedding model dimensions")
        raw_concepts = spec.get("concepts", {})
        if not isinstance(raw_concepts, dict):
            raise ValueError("Invalid concept table in local embedding model")
        self._concepts: list[tuple[int, tuple[str, ...]]] = []
        for idx_str, terms in raw_concepts.items():
            idx = int(idx_str)
            if not (0 <= idx < self.hash_offset):
                raise ValueError(f"Concept index {idx} out of bounds [0, {self.hash_offset})")
            cleaned = tuple(self._normalize(str(term)) for term in terms if str(term).strip())
            if cleaned:
                self._concepts.append((idx, cleaned))
        self._hash_buckets = self.dim - self.hash_offset

    @classmethod
    def from_file(cls, path: Path) -> "LocalLexicalEmbedder":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    @staticmethod
    def _normalize(text: str) -> str:
        return normalize("NFKC", text).casefold()

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.sha256(f"{self.seed}:{feature}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % self._hash_buckets
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return self.hash_offset + bucket, sign

    def embed(self, text: str) -> list[float]:
        norm = self._normalize(text)
        vec = [0.0] * self.dim

        # 1. Dedicated semantic concept channels (high precision for domain terms)
        for idx, terms in self._concepts:
            hits = sum(1 for term in terms if term in norm)
            if hits:
                vec[idx] += self.concept_weight * (1.0 + 0.25 * min(hits - 1, 3))

        # 2. ASCII word tokens
        for word in _ASCII_WORD.findall(norm):
            bucket, sign = self._hash_feature(f"w:{word}")
            vec[bucket] += sign * self.token_weight

        # 3. CJK character unigrams and bigrams
        for run in _CJK_RUN.findall(norm):
            for ch in run:
                bucket, sign = self._hash_feature(f"c1:{ch}")
                vec[bucket] += sign * (self.token_weight * 0.5)
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                bucket, sign = self._hash_feature(f"c2:{bg}")
                vec[bucket] += sign * self.bigram_weight

        norm_sq = sum(v * v for v in vec)
        if norm_sq <= 0.0:
            vec[0] = 1.0
            return vec
        inv = 1.0 / math.sqrt(norm_sq)
        return [round(v * inv, 8) for v in vec]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(item) for item in texts]
