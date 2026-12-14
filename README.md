# rag-retrieval-eval

**Measured retrieval quality for RAG: BM25 vs dense vs hybrid, with recall@k, MRR and nDCG@k.**

**[Live demo: https://rag-retrieval-eval.vercel.app](https://rag-retrieval-eval.vercel.app)** (results from this repo's committed synthetic-data run)

[![Live demo page: top of the page, desktop](docs/demo-screenshot.png)](https://rag-retrieval-eval.vercel.app)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![CI](https://github.com/cdtalley/rag-retrieval-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/cdtalley/rag-retrieval-eval/actions/workflows/ci.yml)

![Results on the synthetic lab-ops corpus: hybrid MRR 0.750, dense 0.725, BM25 0.650 (MiniLM, synthetic data)](docs/demo_results.png)

Most RAG demos show a chatbot. This one measures whether the right chunks come back. It builds a labeled synthetic lab-ops corpus, chunks it, runs three retrievers, scores them, and grounds answers with citations (or refuses when retrieval cannot support the answer).

### Client story (illustrative scenario · not a named client)

1. **The situation:** A biotech lab with SOPs, drafts, and Slack notes wants an internal RAG assistant that answers from the current procedure.
2. **What breaks:** Withdrawn drafts reuse the same jargon with the wrong numbers. Search can rank that outdated text first, so the assistant cites a superseded interval or threshold.
3. **What I built:** Drake Talley built a retrieval evaluation harness that scores BM25, dense (MiniLM), and hybrid RRF with recall@k / MRR / nDCG@k on a labeled corpus that includes superseded-draft adversaries, plus extractive cite-or-refuse grounding.
4. **How you know it works:** On this repo's synthetic MiniLM run, aggregate hybrid MRR is 0.750 vs BM25 0.650; on adversarial queries that quote a withdrawn number, hybrid MRR falls to 0.444 — the scorecard shows the rank collapse.

**Roles this maps to:** Forward Deployed Engineer, AI Engineer, ML Engineer, Data Scientist.

## In plain language

AI assistants that answer from company documents are only as good as the passages they find first, yet most demos never measure that step. This project builds a made-up set of lab documents, including superseded drafts that reuse the same jargon, and compares keyword search, meaning-based search, and a blend. On this synthetic set the right passage is usually somewhere in the top 10 (recall@10 is 0.983 for all three), but it is often not first: hybrid MRR is 0.750, dense 0.725, and BM25 0.650. On questions that quote the wrong draft, MRR falls to about 0.38–0.44. A team can use the same method to tell whether a bad answer came from the search step or from the AI writing the reply.

## The business problem

Teams ship RAG and then argue about answer quality without knowing if retrieval is the failure. A wrong answer can mean the generator hallucinated, or it can mean the retriever never surfaced the right paragraph. Without labeled queries and ranking metrics, you cannot tell which.

**Who it's for:** Applied AI engineers who need to show measured retrieval (not just a demo chat), and anyone comparing keyword, dense and hybrid ranking on a corpus they control.

## Production context

Drake Talley has built RAG document search on regulated corpora and evaluated chunking configurations against labeled query sets. This repository is the public measurement half of that work: synthetic data only. No client documents or labels are included. Numbers in [Results](#results-synthetic-data) come from running the harness in this repo.

## Architecture

```mermaid
flowchart LR
    C[Synthetic corpus<br/>Acme Lab Ops SOPs] --> K[Chunker<br/>sentence windows + overlap]
    K --> B[BM25]
    K --> D[Dense<br/>MiniLM via fastembed]
    B --> H[Hybrid RRF]
    D --> H
    B --> E[Eval harness<br/>recall@k MRR nDCG@k]
    D --> E
    H --> E
    B --> G[Grounding<br/>cite or refuse]
    D --> G
    H --> G
```

| Module | What it does |
|---|---|
| `corpus.py` | 26 synthetic lab-ops documents, including superseded drafts and memos, each labeled `[SYNTHETIC]`. |
| `chunking.py` | Sentence-packed windows (~420 chars, 60 overlap). |
| `bm25.py` | Okapi BM25, pure Python. |
| `dense.py` | MiniLM-L6-v2 via fastembed ONNX; deterministic hashed trigram fallback if the model cannot load. |
| `hybrid.py` | Reciprocal Rank Fusion of BM25 and dense. |
| `metrics.py` | recall@k, MRR, nDCG@k. |
| `grounding.py` | Extractive answers with `[chunk_id]` citations; refuses on the intentional miss. |
| `evaluate.py` / `demo.py` | Runs all approaches and writes `docs/`. |

## Results (synthetic data)

Everything below is from `rag-retrieval-eval demo --dense fastembed` in this repo. Dense backend: **fastembed** / `sentence-transformers/all-MiniLM-L6-v2`. Corpus: 26 documents → 47 chunks. 30 labeled queries scored; 2 intentional failure cases excluded from aggregates. The corpus includes superseded drafts, a Slack export, a vendor brochure, and an unadopted memo that reuse SOP jargon with the wrong numbers. Raw output: [`docs/results.json`](docs/results.json). Report: [`docs/report.md`](docs/report.md).

CI runs the same suite with `--dense hash` (no model download). Hash aggregate MRR is lower for the dense arm (0.6315) than MiniLM (0.7250). The table below is the MiniLM run.

### Aggregate

| Approach | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.9833 | 0.9833 | 0.6500 | 0.7214 | 0.7214 |
| dense | 0.9833 | 0.9833 | 0.7250 | 0.7811 | 0.7811 |
| hybrid | 0.9833 | 0.9833 | **0.7500** | **0.8007** | **0.8007** |

Best by MRR: **hybrid**. Best by nDCG@10: **hybrid**. Recall@10 is high because the right chunk is usually in the top 10. MRR is not, because a distractor often ranks first.

### Where approaches lose

- **bm25** MRR 0.6500 vs hybrid 0.7500 (gap 0.1000). On adversarial queries that quote a withdrawn number, BM25 MRR is 0.3796.
- **dense** MRR 0.7250 vs hybrid 0.7500 (gap 0.0250). On those same adversarial queries, dense MRR is 0.4167.
- **hybrid** leads the aggregate. On paraphrase queries it does not: dense MRR 0.9000 and nDCG@10 0.8384 versus hybrid 0.8000 and 0.7687. Reciprocal rank fusion can dilute a strong dense ranking when BM25 is weak on that query.

### Keyword, paraphrase, and adversarial

| Query kind | Approach | Recall@5 | MRR | nDCG@10 |
|---|---|---:|---:|---:|
| keyword | bm25 | 1.0000 | 0.7396 | 0.8073 |
| keyword | dense | 1.0000 | 0.8438 | 0.8847 |
| keyword | hybrid | 1.0000 | 0.9062 | 0.9308 |
| paraphrase | bm25 | 0.9000 | 0.8500 | 0.7804 |
| paraphrase | dense | 0.9000 | 0.9000 | 0.8384 |
| paraphrase | hybrid | 0.9000 | 0.8000 | 0.7687 |
| adversarial | bm25 | 1.0000 | 0.3796 | 0.5359 |
| adversarial | dense | 1.0000 | 0.4167 | 0.5650 |
| adversarial | hybrid | 1.0000 | 0.4444 | 0.5873 |

Adversarial recall@5 is 1.0000 because the labeled SOP is still inside the top 5. The MRR near 0.4 means a distractor is usually ahead of it.

### Intentional retrieval failures

Query `q_failure_wifi`: "What is the lab guest Wi-Fi password and network name?"

Query `q_failure_door`: "What is the lab building door code for weekend entry?"

Neither topic is in the corpus. Hybrid still returns some chunks. Grounding refuses both. For the Wi-Fi question:

> I cannot answer from the retrieved lab-ops corpus. No document covers guest Wi-Fi credentials (or any network passwords). Refusing rather than guessing.

## Quickstart

```bash
git clone https://github.com/cdtalley/rag-retrieval-eval.git
cd rag-retrieval-eval
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dense]"

make demo        # writes docs/results.json, interactive.json, report.md
make test
python3 scripts/build_site.py   # static page in site/ (also the Vercel build)
```

Force the deterministic dense fallback (no neural model):

```bash
rag-retrieval-eval demo --dense hash
```

If fastembed cannot load under `--dense auto`, the harness falls back to hashed character-trigram projections and records that plainly in `docs/results.json`. It does not invent neural-model numbers.

## Project structure

```
rag-retrieval-eval/
├── src/rag_retrieval_eval/
│   ├── corpus.py        # synthetic documents
│   ├── queries.py       # labeled queries + failure case
│   ├── chunking.py
│   ├── bm25.py
│   ├── dense.py         # fastembed MiniLM or hash fallback
│   ├── hybrid.py        # RRF
│   ├── metrics.py
│   ├── grounding.py
│   ├── evaluate.py
│   ├── demo.py
│   └── cli.py
├── tests/
├── docs/                # committed measured output
├── scripts/build_site.py
├── vercel.json
└── Makefile
```

## Design tradeoffs

| Decision | Why | Cost |
|---|---|---|
| **Measure retrieval, not chat fluency.** | Answer quality without retrieval metrics hides the usual failure mode. | No multi-turn demo agent. |
| **Three approaches, same labels.** | Shows when keyword wins, when dense wins, and when fusion helps or hurts. | Hybrid is one RRF setting, not a tuned weight search. |
| **Synthetic labeled corpus.** | Reproducible, publishable, no NDA risk. | Not a substitute for a client gold set. |
| **Extractive grounding.** | Citations are real chunk ids; refusal is deterministic. | No generative paraphrase of the answer. |
| **Optional fastembed, required numpy.** | CI and constrained environments still run; dense path upgrades when ONNX MiniLM is available. | Fallback is not a neural embedding—results say so. |

## Limitations

- Labels are author-written on a synthetic corpus.
- Chunk relevance uses document targets plus phrase anchors; multi-chunk docs can share credit.
- nDCG uses those graded labels; a different labeling scheme would change the absolute numbers.
- The failure case proves refuse-closed grounding, not that every miss is detected automatically—ungrounded retrieval still needs the label or a stronger faithfulness check in production.

## License

MIT. Built by [Drake Talley](https://github.com/cdtalley).
