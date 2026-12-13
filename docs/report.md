# Retrieval evaluation report

Generated: 2026-12-13T01:36:13Z

Corpus: **SYNTHETIC Acme Lab Ops knowledge base** - 26 documents, 47 chunks. All content is synthetic.

Dense backend: `fastembed` / `sentence-transformers/all-MiniLM-L6-v2`
Dense embeddings via fastembed ONNX model sentence-transformers/all-MiniLM-L6-v2.

Queries scored (excluding intentional failure cases): 30. Failure cases: 2.

## Aggregate metrics

| Approach | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.9833 | 0.9833 | 0.6500 | 0.7214 | 0.7214 |
| dense | 0.9833 | 0.9833 | 0.7250 | 0.7811 | 0.7811 |
| hybrid | 0.9833 | 0.9833 | 0.7500 | 0.8007 | 0.8007 |

Best by MRR: **hybrid**. Best by nDCG@10: **hybrid**.

## Where approaches lose

- `bm25` MRR 0.6500 vs best 0.7500 (gap 0.1000)
- `dense` MRR 0.7250 vs best 0.7500 (gap 0.0250)

### keyword queries

| Approach | Recall@5 | MRR | nDCG@10 |
| --- | --- | --- | --- |
| bm25 | 1.0000 | 0.7396 | 0.8073 |
| dense | 1.0000 | 0.8438 | 0.8847 |
| hybrid | 1.0000 | 0.9062 | 0.9308 |

### paraphrase queries

| Approach | Recall@5 | MRR | nDCG@10 |
| --- | --- | --- | --- |
| bm25 | 0.9000 | 0.8500 | 0.7804 |
| dense | 0.9000 | 0.9000 | 0.8384 |
| hybrid | 0.9000 | 0.8000 | 0.7687 |

### adversarial queries

| Approach | Recall@5 | MRR | nDCG@10 |
| --- | --- | --- | --- |
| bm25 | 1.0000 | 0.3796 | 0.5359 |
| dense | 1.0000 | 0.4167 | 0.5650 |
| hybrid | 1.0000 | 0.4444 | 0.5873 |


## Intentional retrieval failures

These questions are not answered by the corpus. Grounding must refuse.

Query `q_failure_wifi`: What is the lab guest Wi-Fi password and network name?

Hybrid top-3 chunk ids: doc_audit#c0, doc_spares#c1, doc_scoring#c0

Grounded answer (hybrid): grounded=False
> I cannot answer from the retrieved lab-ops corpus. No document covers guest Wi-Fi credentials (or any network passwords). Refusing rather than guessing.

Query `q_failure_door`: What is the lab building door code for weekend entry?

Hybrid top-3 chunk ids: doc_shutdown#c1, doc_incident_rumor#c0, doc_vendor_mass_brochure#c1

Grounded answer (hybrid): grounded=False
> I cannot answer from the retrieved lab-ops corpus. No document covers building door codes. Refusing rather than guessing.

## Limits

- Labels are author-written on a synthetic corpus; they are not a client gold set.
- Extractive grounding is overlap-based, not an LLM generator.
- Metrics describe this corpus and these queries only.
