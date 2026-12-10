"""Retrieval metrics: recall@k, MRR, nDCG@k."""

from __future__ import annotations

import math
from dataclasses import dataclass


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = retrieved[:k]
    hit = sum(1 for c in top if c in relevant)
    return hit / len(relevant)


def mrr(retrieved: list[str], relevant: set[str]) -> float:
    for i, cid in enumerate(retrieved, start=1):
        if cid in relevant:
            return 1.0 / i
    return 0.0


def _dcg(relevances: list[float]) -> float:
    return sum(rel / math.log2(i + 1) for i, rel in enumerate(relevances, start=1))


def ndcg_at_k(
    retrieved: list[str],
    graded: dict[str, int],
    k: int,
) -> float:
    if not graded:
        return 0.0
    gains = [float(graded.get(cid, 0)) for cid in retrieved[:k]]
    ideal = sorted((float(v) for v in graded.values()), reverse=True)[:k]
    idcg = _dcg(ideal)
    if idcg == 0:
        return 0.0
    return _dcg(gains) / idcg


@dataclass(frozen=True)
class MetricSet:
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_5: float
    ndcg_at_10: float

    def as_dict(self) -> dict[str, float]:
        return {
            "recall@1": round(self.recall_at_1, 4),
            "recall@3": round(self.recall_at_3, 4),
            "recall@5": round(self.recall_at_5, 4),
            "recall@10": round(self.recall_at_10, 4),
            "mrr": round(self.mrr, 4),
            "ndcg@5": round(self.ndcg_at_5, 4),
            "ndcg@10": round(self.ndcg_at_10, 4),
        }


def score_ranking(
    retrieved: list[str],
    graded: dict[str, int],
) -> MetricSet:
    relevant = {cid for cid, g in graded.items() if g > 0}
    return MetricSet(
        recall_at_1=recall_at_k(retrieved, relevant, 1),
        recall_at_3=recall_at_k(retrieved, relevant, 3),
        recall_at_5=recall_at_k(retrieved, relevant, 5),
        recall_at_10=recall_at_k(retrieved, relevant, 10),
        mrr=mrr(retrieved, relevant),
        ndcg_at_5=ndcg_at_k(retrieved, graded, 5),
        ndcg_at_10=ndcg_at_k(retrieved, graded, 10),
    )


def mean_metrics(rows: list[MetricSet]) -> MetricSet:
    if not rows:
        return MetricSet(0, 0, 0, 0, 0, 0, 0)
    n = len(rows)

    def avg(attr: str) -> float:
        return sum(getattr(r, attr) for r in rows) / n

    return MetricSet(
        recall_at_1=avg("recall_at_1"),
        recall_at_3=avg("recall_at_3"),
        recall_at_5=avg("recall_at_5"),
        recall_at_10=avg("recall_at_10"),
        mrr=avg("mrr"),
        ndcg_at_5=avg("ndcg_at_5"),
        ndcg_at_10=avg("ndcg_at_10"),
    )
