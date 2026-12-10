"""Okapi BM25 over tokenized chunks. Pure Python, no third-party ranker."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+(?:[.#][a-z0-9]+)?", re.I)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


@dataclass
class ScoredChunk:
    chunk_id: str
    score: float
    rank: int


class BM25Index:
    def __init__(
        self,
        chunks: list[Chunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._docs = [tokenize(c.embed_text) for c in chunks]
        self._df: Counter[str] = Counter()
        for toks in self._docs:
            for t in set(toks):
                self._df[t] += 1
        self._N = len(self._docs)
        self._avgdl = sum(len(d) for d in self._docs) / self._N if self._N else 0.0
        self._tf = [Counter(d) for d in self._docs]

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        # Lucene-style idf with floor at epsilon
        return math.log(1.0 + (self._N - df + 0.5) / (df + 0.5))

    def score(self, query: str) -> list[float]:
        q_terms = tokenize(query)
        if not q_terms or not self._docs:
            return [0.0] * len(self.chunks)
        scores = [0.0] * self._N
        for term in q_terms:
            idf = self._idf(term)
            if idf == 0:
                continue
            for i, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if not f:
                    continue
                dl = len(self._docs[i])
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                scores[i] += idf * (f * (self.k1 + 1.0)) / denom
        return scores

    def search(self, query: str, k: int = 10) -> list[ScoredChunk]:
        scores = self.score(query)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        out: list[ScoredChunk] = []
        for rank, i in enumerate(order[:k], start=1):
            out.append(
                ScoredChunk(
                    chunk_id=self.chunks[i].chunk_id,
                    score=float(scores[i]),
                    rank=rank,
                )
            )
        return out
