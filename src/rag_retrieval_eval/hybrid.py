"""Reciprocal Rank Fusion of BM25 and dense rankings."""

from __future__ import annotations

from .bm25 import BM25Index, ScoredChunk
from .dense import DenseIndex


def rrf_fuse(
    rankings: list[list[ScoredChunk]],
    *,
    k: int = 10,
    rrf_k: int = 60,
) -> list[ScoredChunk]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for hit in ranking:
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + hit.rank)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [
        ScoredChunk(chunk_id=cid, score=score, rank=i)
        for i, (cid, score) in enumerate(ordered[:k], start=1)
    ]


class HybridIndex:
    def __init__(
        self,
        bm25: BM25Index,
        dense: DenseIndex,
        *,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 10) -> list[ScoredChunk]:
        ck = max(k, self.candidate_k)
        return rrf_fuse(
            [
                self.bm25.search(query, k=ck),
                self.dense.search(query, k=ck),
            ],
            k=k,
            rrf_k=self.rrf_k,
        )
