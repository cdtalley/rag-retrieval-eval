# BEIR SciFact retrieval benchmark

Generated: 2026-12-26T03:35:49Z

Dataset: **BEIR SciFact** (`test` split).
Download: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip

Corpus: 5183 abstracts. Queries scored: 300. Relevance judgments: 339.

Dense backend: `fastembed` / `sentence-transformers/all-MiniLM-L6-v2`
Dense embeddings via fastembed ONNX model sentence-transformers/all-MiniLM-L6-v2.

Index build time: 57.762s. Hybrid: RRF with rrf_k=60, candidate_k=100.

## Aggregate metrics

| Approach | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.7176 | 0.7805 | 0.6365 | 0.6659 | 15.82 |
| dense | 0.7379 | 0.7833 | 0.6047 | 0.6451 | 3.57 |
| hybrid | 0.7464 | 0.8172 | 0.6483 | 0.6861 | 19.68 |

Best by MRR@10: **hybrid**. Best by nDCG@10: **hybrid**. Best by Recall@10: **hybrid**.

These numbers are measured, not invented. Reproduce with:

```bash
pip install -e ".[dev,dense]"
rag-retrieval-eval scifact --dense fastembed --out docs
```

