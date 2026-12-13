# rag-retrieval-eval

**Measured retrieval quality for RAG: BM25 vs dense vs hybrid, with recall@k, MRR and nDCG@k.**

**[Live demo: https://rag-retrieval-eval.vercel.app](https://rag-retrieval-eval.vercel.app)** (results from this repo's committed synthetic-data run)

[![Live demo page: top of the page, desktop](docs/demo-screenshot.png)](https://rag-retrieval-eval.vercel.app)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![CI](https://github.com/cdtalley/rag-retrieval-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/cdtalley/rag-retrieval-eval/actions/workflows/ci.yml)

![Results on the synthetic lab-ops corpus: hybrid MRR 1.000, dense 0.976, BM25 0.952, with MRR and nDCG@10 by approach (synthetic data)](docs/demo_results.png)

Most RAG demos show a chatbot. This one measures whether the right chunks come back. It builds a labeled synthetic lab-ops corpus, chunks it, runs three retrievers, scores them, and grounds answers with citations (or refuses when retrieval cannot support the answer).

## In plain language

AI assistants that answer from company documents are only as good as the passages they find first, yet most demos never measure that step. This project builds a made-up set of lab documents with known right answers and compares three ways of searching it: keyword matching, meaning-based search, and a blend of both. On this synthetic set the blend put the right passage first on every question (a score of 1.000), ahead of meaning-based search (0.976) and keyword matching (0.952). A team can use the same method to tell whether a bad answer came from the search step or from the AI writing the reply.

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
| `corpus.py` | 18 synthetic lab-ops documents, each labeled `[SYNTHETIC]`. |
| `chunking.py` | Sentence-packed windows (~420 chars, 60 overlap). |
| `bm25.py` | Okapi BM25, pure Python. |
| `dense.py` | MiniLM-L6-v2 via fastembed ONNX; deterministic hashed trigram fallback if the model cannot load. |
| `hybrid.py` | Reciprocal Rank Fusion of BM25 and dense. |
| `metrics.py` | recall@k, MRR, nDCG@k. |
| `grounding.py` | Extractive answers with `[chunk_id]` citations; refuses on the intentional miss. |
| `evaluate.py` / `demo.py` | Runs all approaches and writes `docs/`. |

## Results (synthetic data)

Everything below is from `rag-retrieval-eval demo --dense auto` on this box. Dense backend: **fastembed** / `sentence-transformers/all-MiniLM-L6-v2`. Corpus: 18 documents → 33 chunks. 21 labeled queries scored; 1 intentional failure case excluded from aggregates. Raw output: [`docs/results.json`](docs/results.json). Report: [`docs/report.md`](docs/report.md).

### Aggregate

| Approach | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.9762 | 0.9762 | 0.9524 | 0.9464 | 0.9464 |
| dense | 0.9762 | **1.0000** | 0.9762 | 0.9595 | 0.9680 |
| hybrid | 0.9762 | 0.9762 | **1.0000** | **0.9787** | **0.9787** |

Best by MRR: **hybrid**. Best by nDCG@10: **hybrid**.

### Where approaches lose

- **bm25** MRR 0.9524 vs hybrid 1.0000 (gap 0.0476). On paraphrase queries BM25 MRR drops to 0.9000 and nDCG@10 to 0.8488.
- **dense** MRR 0.9762 vs hybrid 1.0000 (gap 0.0238). On the exact-jargon query about the TIC CV% threshold, dense ranked the labeled chunk second (MRR 0.50) while BM25 and hybrid put it first.
- **hybrid** wins the aggregate but loses on paraphrase **recall@10** and **nDCG@10** to dense alone (1.0000 / 0.9393 vs hybrid 0.9000 / 0.9103). RRF can dilute a strong dense ranking when BM25 is weak on that query.

### Keyword vs paraphrase

| Query kind | Approach | Recall@5 | MRR | nDCG@10 |
|---|---|---:|---:|---:|
| keyword | bm25 | 1.0000 | 0.9688 | 0.9769 |
| keyword | dense | 1.0000 | 0.9688 | 0.9769 |
| keyword | hybrid | 1.0000 | 1.0000 | 1.0000 |
| paraphrase | bm25 | 0.9000 | 0.9000 | 0.8488 |
| paraphrase | dense | 0.9000 | 1.0000 | 0.9393 |
| paraphrase | hybrid | 0.9000 | 1.0000 | 0.9103 |

### Intentional retrieval failure

Query `q_failure_wifi`: "What is the lab guest Wi-Fi password and network name?"

That topic is not in the corpus. Hybrid still returns some chunks (they are irrelevant). Grounding refuses:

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
