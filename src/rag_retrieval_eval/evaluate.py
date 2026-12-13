"""Run BM25, dense, and hybrid retrieval; score against labeled queries."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .bm25 import BM25Index, ScoredChunk
from .chunking import Chunk, chunk_documents, resolve_relevance
from .corpus import load_documents
from .dense import DenseIndex
from .grounding import ground_answer
from .hybrid import HybridIndex
from .metrics import MetricSet, mean_metrics, score_ranking
from .queries import LabeledQuery, load_queries

ApproachSearch = Callable[[str, int], list[ScoredChunk]]


@dataclass
class Pipeline:
    chunks: list[Chunk]
    chunks_by_id: dict[str, Chunk]
    queries: list[LabeledQuery]
    relevance: dict[str, dict[str, int]]
    bm25: BM25Index
    dense: DenseIndex
    hybrid: HybridIndex
    approaches: dict[str, ApproachSearch]

    @classmethod
    def build(cls, *, dense_prefer: str = "auto", k_default: int = 10) -> Pipeline:
        docs = load_documents()
        chunks = chunk_documents(docs)
        queries = load_queries()
        relevance = resolve_relevance(queries, chunks)
        bm25 = BM25Index(chunks)
        dense = DenseIndex.build(chunks, prefer=dense_prefer)
        hybrid = HybridIndex(bm25, dense)
        approaches = {
            "bm25": bm25.search,
            "dense": dense.search,
            "hybrid": hybrid.search,
        }
        return cls(
            chunks=chunks,
            chunks_by_id={c.chunk_id: c for c in chunks},
            queries=queries,
            relevance=relevance,
            bm25=bm25,
            dense=dense,
            hybrid=hybrid,
            approaches=approaches,
        )


def _hit_dict(hit: ScoredChunk, chunks_by_id: dict[str, Chunk]) -> dict[str, Any]:
    ch = chunks_by_id[hit.chunk_id]
    return {
        "chunk_id": hit.chunk_id,
        "doc_id": ch.doc_id,
        "title": ch.title,
        "score": round(hit.score, 6),
        "rank": hit.rank,
        "text": ch.text,
    }


def evaluate_pipeline(pipe: Pipeline, *, k: int = 10) -> dict[str, Any]:
    per_approach_metrics: dict[str, list[MetricSet]] = {name: [] for name in pipe.approaches}
    query_rows: list[dict[str, Any]] = []

    for q in pipe.queries:
        graded = pipe.relevance.get(q.query_id, {})
        # Failure cases are excluded from aggregate retrieval metrics
        include_in_aggregate = not q.failure_case and bool(graded)
        approach_payload: dict[str, Any] = {}

        for name, search in pipe.approaches.items():
            hits = search(q.text, k)
            retrieved_ids = [h.chunk_id for h in hits]
            metrics = score_ranking(retrieved_ids, graded)
            if include_in_aggregate:
                per_approach_metrics[name].append(metrics)

            grounded = ground_answer(
                q.text,
                retrieved_ids,
                pipe.chunks_by_id,
                relevant=graded,
                failure_case=q.failure_case,
            )
            approach_payload[name] = {
                "hits": [_hit_dict(h, pipe.chunks_by_id) for h in hits],
                "metrics": metrics.as_dict(),
                "grounded_answer": {
                    "answer": grounded.answer,
                    "citations": grounded.citations,
                    "grounded": grounded.grounded,
                    "reason": grounded.reason,
                },
            }

        query_rows.append(
            {
                "id": q.query_id,
                "text": q.text,
                "kind": q.kind,
                "failure_case": q.failure_case,
                "notes": q.notes,
                "relevant": graded,
                "approaches": approach_payload,
            }
        )

    aggregate = {name: mean_metrics(rows).as_dict() for name, rows in per_approach_metrics.items()}
    # Per-kind breakdown (exclude failure). Order is stable for the report.
    by_kind: dict[str, dict[str, dict[str, float]]] = {}
    present_kinds = {qr["kind"] for qr in query_rows if not qr["failure_case"]}
    preferred = ("keyword", "paraphrase", "adversarial")
    kind_order = [k for k in preferred if k in present_kinds]
    kind_order += sorted(present_kinds - set(kind_order))
    for kind in kind_order:
        by_kind[kind] = {}
        for name in pipe.approaches:
            rows = [
                score_ranking(
                    [h["chunk_id"] for h in qr["approaches"][name]["hits"]],
                    qr["relevant"],
                )
                for qr in query_rows
                if qr["kind"] == kind and not qr["failure_case"]
            ]
            by_kind[kind][name] = mean_metrics(rows).as_dict()

    # Who wins on macro MRR / nDCG@10
    def _best(metric_key: str) -> str:
        return max(aggregate, key=lambda n: aggregate[n][metric_key])

    losers = []
    for name in pipe.approaches:
        if aggregate[name]["mrr"] < aggregate[_best("mrr")]["mrr"]:
            losers.append(
                {
                    "approach": name,
                    "mrr": aggregate[name]["mrr"],
                    "best_mrr": aggregate[_best("mrr")]["mrr"],
                    "gap": round(aggregate[_best("mrr")]["mrr"] - aggregate[name]["mrr"], 4),
                }
            )

    return {
        "corpus": {
            "label": "SYNTHETIC Acme Lab Ops knowledge base",
            "n_documents": len({c.doc_id for c in pipe.chunks}),
            "n_chunks": len(pipe.chunks),
            "chunk_size_chars": 420,
            "chunk_overlap_chars": 60,
        },
        "dense": {
            "backend": pipe.dense.backend,
            "model_id": pipe.dense.model_id,
            "note": pipe.dense.note,
            "dim": int(pipe.dense.matrix.shape[1]),
        },
        "n_queries_scored": sum(1 for q in pipe.queries if not q.failure_case),
        "n_failure_cases": sum(1 for q in pipe.queries if q.failure_case),
        "k": k,
        "aggregate": aggregate,
        "by_kind": by_kind,
        "best_by_mrr": _best("mrr"),
        "best_by_ndcg@10": _best("ndcg@10"),
        "where_approaches_lose": losers,
        "queries": query_rows,
    }
