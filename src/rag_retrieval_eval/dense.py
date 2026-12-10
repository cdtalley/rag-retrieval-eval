"""Dense retrieval: MiniLM via fastembed when available, else hashed n-gram fallback.

Never silently pretends a neural model ran. Backend name is recorded in results.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .bm25 import ScoredChunk
from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+", re.I)

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
FALLBACK_NAME = "hashed-char-trigram-projection"
FALLBACK_DIM = 384


class Embedder(Protocol):
    name: str
    model_id: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _hash_seed(text: str, dim: int, salt: bytes) -> np.ndarray:
    """Deterministic +/-1 projection features from character trigrams + tokens."""
    vec = np.zeros(dim, dtype=np.float64)
    text_l = text.lower()
    feats: list[str] = []
    padded = f"  {text_l}  "
    for i in range(len(padded) - 2):
        feats.append(padded[i : i + 3])
    feats.extend(_TOKEN.findall(text_l))
    for feat in feats:
        digest = hashlib.blake2b(salt + feat.encode(), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


class HashEmbedder:
    """Deterministic bag-of-trigrams random projection. Not a neural model."""

    name = FALLBACK_NAME
    model_id = FALLBACK_NAME

    def __init__(self, dim: int = FALLBACK_DIM, seed: int = 42) -> None:
        self.dim = dim
        self._salt = seed.to_bytes(4, "little")

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.vstack([_hash_seed(t, self.dim, self._salt) for t in texts])


class FastEmbedEmbedder:
    name = "fastembed"
    model_id = MINILM

    def __init__(self, model_name: str = MINILM) -> None:
        from fastembed import TextEmbedding

        self.model_id = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = list(self._model.embed(texts))
        arr = np.asarray(vectors, dtype=np.float64)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return arr / norms


def build_embedder(prefer: str = "auto") -> tuple[Any, str]:
    """prefer: auto | fastembed | hash."""
    if prefer == "hash":
        return HashEmbedder(), (
            "Deterministic hashed character-trigram projection "
            "(explicit --dense hash; no neural model loaded)."
        )
    if prefer in ("auto", "fastembed"):
        try:
            emb = FastEmbedEmbedder()
            emb.embed(["ping"])
            return emb, f"Dense embeddings via fastembed ONNX model {MINILM}."
        except Exception as exc:
            if prefer == "fastembed":
                raise
            emb = HashEmbedder()
            return emb, (
                "fastembed MiniLM unavailable "
                f"({type(exc).__name__}: {exc}); "
                f"using deterministic fallback {FALLBACK_NAME}."
            )
    raise ValueError(f"Unknown dense backend prefer={prefer!r}")


@dataclass
class DenseIndex:
    chunks: list[Chunk]
    matrix: np.ndarray
    backend: str
    model_id: str
    note: str
    _embedder: Any = field(repr=False, default=None)

    @classmethod
    def build(cls, chunks: list[Chunk], prefer: str = "auto") -> DenseIndex:
        embedder, note = build_embedder(prefer)
        texts = [c.embed_text for c in chunks]
        matrix = embedder.embed(texts)
        return cls(
            chunks=chunks,
            matrix=matrix,
            backend=embedder.name,
            model_id=embedder.model_id,
            note=note,
            _embedder=embedder,
        )

    def search(self, query: str, k: int = 10) -> list[ScoredChunk]:
        assert self._embedder is not None
        q = self._embedder.embed([query])[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)
        out: list[ScoredChunk] = []
        for rank, i in enumerate(order[:k], start=1):
            out.append(
                ScoredChunk(
                    chunk_id=self.chunks[int(i)].chunk_id,
                    score=float(scores[int(i)]),
                    rank=rank,
                )
            )
        return out
