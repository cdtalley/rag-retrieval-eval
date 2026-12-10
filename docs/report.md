# Retrieval evaluation report

Generated: 2026-12-10T09:44:06Z

Corpus: **SYNTHETIC Acme Lab Ops knowledge base** - 18 documents, 33 chunks. All content is synthetic.

Dense backend: `fastembed` / `sentence-transformers/all-MiniLM-L6-v2`
Dense embeddings via fastembed ONNX model sentence-transformers/all-MiniLM-L6-v2.

Queries scored (excluding the intentional failure case): 21. Failure cases: 1.

## Aggregate metrics

| Approach | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.9762 | 0.9762 | 0.9524 | 0.9464 | 0.9464 |
| dense | 0.9762 | 1.0000 | 0.9762 | 0.9595 | 0.9680 |
| hybrid | 0.9762 | 0.9762 | 1.0000 | 0.9787 | 0.9787 |

Best by MRR: **hybrid**. Best by nDCG@10: **hybrid**.

## Where approaches lose

- `bm25` MRR 0.9524 vs best 1.0000 (gap 0.0476)
- `dense` MRR 0.9762 vs best 1.0000 (gap 0.0238)

### keyword queries

| Approach | Recall@5 | MRR | nDCG@10 |
| --- | --- | --- | --- |
| bm25 | 1.0000 | 0.9688 | 0.9769 |
| dense | 1.0000 | 0.9688 | 0.9769 |
| hybrid | 1.0000 | 1.0000 | 1.0000 |

### paraphrase queries

| Approach | Recall@5 | MRR | nDCG@10 |
| --- | --- | --- | --- |
| bm25 | 0.9000 | 0.9000 | 0.8488 |
| dense | 0.9000 | 1.0000 | 0.9393 |
| hybrid | 0.9000 | 1.0000 | 0.9103 |


## Intentional retrieval failure

Query `q_failure_wifi`: What is the lab guest Wi-Fi password and network name?

Hybrid top-3 chunk ids: doc_audit#c0, doc_spares#c1, doc_scoring#c0

Grounded answer (hybrid): grounded=False
> I cannot answer from the retrieved lab-ops corpus. No document covers guest Wi-Fi credentials (or any network passwords). Refusing rather than guessing.

## Limits

- Labels are author-written on a synthetic corpus; they are not a client gold set.
- Extractive grounding is overlap-based, not an LLM generator.
- Metrics describe this corpus and these queries only.
