"""Run BM25 / dense / hybrid on BEIR SciFact and write measured results.

Never invent metrics: numbers come only from scoring real rankings against
public SciFact qrels, then averaging.
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .bm25 import BM25Index
from .dense import DenseIndex
from .hybrid import HybridIndex
from .metrics import MetricSet, mean_metrics, score_ranking
from .scifact import SciFactSplit, load_scifact

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


def _latency_stats(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {
            "n": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "total_ms": 0.0,
        }
    ordered = sorted(samples_ms)
    n = len(ordered)
    p95_idx = min(n - 1, max(0, round(0.95 * (n - 1))))
    return {
        "n": n,
        "mean_ms": round(statistics.fmean(ordered), 3),
        "p50_ms": round(statistics.median(ordered), 3),
        "p95_ms": round(ordered[p95_idx], 3),
        "total_ms": round(sum(ordered), 3),
    }


def evaluate_scifact(
    split: SciFactSplit,
    *,
    dense_prefer: str = "auto",
    k: int = 10,
    candidate_k: int = 100,
) -> dict[str, Any]:
    """Index SciFact once, retrieve for every labeled query, score + time."""
    t0 = time.perf_counter()
    bm25 = BM25Index(split.corpus)
    dense = DenseIndex.build(split.corpus, prefer=dense_prefer)
    hybrid = HybridIndex(bm25, dense, candidate_k=candidate_k)
    index_s = time.perf_counter() - t0

    approaches = {
        "bm25": bm25.search,
        "dense": dense.search,
        "hybrid": hybrid.search,
    }

    per_metrics: dict[str, list[MetricSet]] = {name: [] for name in approaches}
    latencies_ms: dict[str, list[float]] = {name: [] for name in approaches}
    query_rows: list[dict[str, Any]] = []

    for q in split.queries:
        graded = split.qrels[q.query_id]
        row_approaches: dict[str, Any] = {}
        for name, search in approaches.items():
            t1 = time.perf_counter()
            hits = search(q.text, k)
            elapsed_ms = (time.perf_counter() - t1) * 1000.0
            latencies_ms[name].append(elapsed_ms)
            retrieved = [h.chunk_id for h in hits]
            metrics = score_ranking(retrieved, graded)
            per_metrics[name].append(metrics)
            row_approaches[name] = {
                "latency_ms": round(elapsed_ms, 3),
                "metrics": {
                    **metrics.as_dict(),
                    # Retrieved list is length k, so mrr == mrr@k.
                    "mrr@10": round(metrics.mrr, 4),
                },
                "top_ids": retrieved,
            }
        query_rows.append(
            {
                "id": q.query_id,
                "text": q.text,
                "n_relevant": len(graded),
                "relevant": graded,
                "approaches": row_approaches,
            }
        )

    aggregate: dict[str, dict[str, float]] = {}
    for name, rows in per_metrics.items():
        base = mean_metrics(rows).as_dict()
        aggregate[name] = {
            **base,
            "mrr@10": base["mrr"],
        }

    latency = {name: _latency_stats(vals) for name, vals in latencies_ms.items()}

    def _best(metric_key: str) -> str:
        return max(aggregate, key=lambda n: aggregate[n][metric_key])

    return {
        "benchmark": "BEIR SciFact",
        "benchmark_url": "https://github.com/beir-cellar/beir",
        "dataset_url": split.source_url,
        "split": split.name,
        "corpus": {
            "n_documents": split.n_docs,
            "n_queries": split.n_queries,
            "n_judgments": split.n_judgments,
            "unit": "one abstract = one retrieval unit (no extra chunking)",
        },
        "dense": {
            "backend": dense.backend,
            "model_id": dense.model_id,
            "note": dense.note,
            "dim": int(dense.matrix.shape[1]),
        },
        "hybrid": {
            "method": "reciprocal_rank_fusion",
            "rrf_k": hybrid.rrf_k,
            "candidate_k": hybrid.candidate_k,
        },
        "k": k,
        "index_build_seconds": round(index_s, 3),
        "aggregate": aggregate,
        "latency_ms": latency,
        "best_by_mrr@10": _best("mrr@10"),
        "best_by_ndcg@10": _best("ndcg@10"),
        "best_by_recall@10": _best("recall@10"),
        "queries": query_rows,
    }


def write_scifact_report(results: dict[str, Any], path: Path) -> None:
    agg = results["aggregate"]
    lat = results["latency_ms"]
    headers = [
        "Approach",
        "Recall@5",
        "Recall@10",
        "MRR@10",
        "nDCG@10",
        "Mean latency (ms)",
    ]
    rows = []
    for name in ("bm25", "dense", "hybrid"):
        m = agg[name]
        rows.append(
            [
                name,
                f"{m['recall@5']:.4f}",
                f"{m['recall@10']:.4f}",
                f"{m['mrr@10']:.4f}",
                f"{m['ndcg@10']:.4f}",
                f"{lat[name]['mean_ms']:.2f}",
            ]
        )

    def _table(cols: list[str], body: list[list[str]]) -> str:
        line = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        return line + "\n" + sep + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in body)

    lines = [
        "# BEIR SciFact retrieval benchmark",
        "",
        f"Generated: {results['generated_at']}",
        "",
        f"Dataset: **{results['benchmark']}** (`{results['split']}` split).",
        f"Download: {results['dataset_url']}",
        "",
        f"Corpus: {results['corpus']['n_documents']} abstracts. "
        f"Queries scored: {results['corpus']['n_queries']}. "
        f"Relevance judgments: {results['corpus']['n_judgments']}.",
        "",
        f"Dense backend: `{results['dense']['backend']}` / `{results['dense']['model_id']}`",
        results["dense"]["note"],
        "",
        f"Index build time: {results['index_build_seconds']:.3f}s. "
        f"Hybrid: RRF with rrf_k={results['hybrid']['rrf_k']}, "
        f"candidate_k={results['hybrid']['candidate_k']}.",
        "",
        "## Aggregate metrics",
        "",
        _table(headers, rows),
        "",
        f"Best by MRR@10: **{results['best_by_mrr@10']}**. "
        f"Best by nDCG@10: **{results['best_by_ndcg@10']}**. "
        f"Best by Recall@10: **{results['best_by_recall@10']}**.",
        "",
        "These numbers are measured, not invented. Reproduce with:",
        "",
        "```bash",
        'pip install -e ".[dev,dense]"',
        "rag-retrieval-eval scifact --dense fastembed --out docs",
        "```",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_scifact_benchmark(
    *,
    dense_prefer: str = "auto",
    out_dir: Path | None = None,
    cache_dir: Path | None = None,
    data_dir: Path | None = None,
    split: str = "test",
    k: int = 10,
) -> dict[str, Any]:
    out = out_dir or DOCS
    out.mkdir(parents=True, exist_ok=True)
    data = load_scifact(split=split, cache_dir=cache_dir, data_dir=data_dir)
    results = evaluate_scifact(data, dense_prefer=dense_prefer, k=k)
    results["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results["package"] = "rag-retrieval-eval"
    results["reproduce"] = {
        "command": f"rag-retrieval-eval scifact --dense {dense_prefer} --out {out}",
        "python": ">=3.10",
        "optional_extra": "dense (fastembed)",
    }

    (out / "scifact_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_scifact_report(results, out / "scifact_report.md")
    return results
