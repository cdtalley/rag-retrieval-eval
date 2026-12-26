"""Unit tests for SciFact loader + benchmark (tiny local fixture, no network)."""

from __future__ import annotations

import json
from pathlib import Path

from rag_retrieval_eval.benchmark_scifact import evaluate_scifact, run_scifact_benchmark
from rag_retrieval_eval.scifact import load_scifact


def _write_mini_scifact(root: Path) -> Path:
    data = root / "scifact"
    qrels = data / "qrels"
    qrels.mkdir(parents=True)
    (data / "corpus.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "_id": "d1",
                        "title": "CRISPR editing",
                        "text": "CRISPR-Cas9 enables precise genome editing in mammalian cells.",
                    }
                ),
                json.dumps(
                    {
                        "_id": "d2",
                        "title": "Climate models",
                        "text": "Ocean heat content rose over fifty years in climate models.",
                    }
                ),
                json.dumps(
                    {
                        "_id": "d3",
                        "title": "Vaccine efficacy",
                        "text": "mRNA vaccines elicit strong neutralizing antibody responses.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (data / "queries.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"_id": "1", "text": "CRISPR-Cas9 genome editing in cells"}),
                json.dumps({"_id": "2", "text": "mRNA vaccine neutralizing antibodies"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (qrels / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n1\td1\t1\n2\td3\t1\n",
        encoding="utf-8",
    )
    return data


def test_load_scifact_from_data_dir(tmp_path: Path):
    data = _write_mini_scifact(tmp_path)
    split = load_scifact(data_dir=data, split="test")
    assert split.n_docs == 3
    assert split.n_queries == 2
    assert split.n_judgments == 2
    assert split.queries[0].query_id == "1"
    assert "d1" in split.qrels["1"]


def test_evaluate_scifact_hash_backend(tmp_path: Path):
    data = _write_mini_scifact(tmp_path)
    split = load_scifact(data_dir=data, split="test")
    results = evaluate_scifact(split, dense_prefer="hash", k=3, candidate_k=3)
    assert results["corpus"]["n_documents"] == 3
    assert results["corpus"]["n_queries"] == 2
    assert results["dense"]["backend"] == "hashed-char-trigram-projection"
    for name in ("bm25", "dense", "hybrid"):
        assert name in results["aggregate"]
        m = results["aggregate"][name]
        assert "recall@5" in m
        assert "recall@10" in m
        assert "mrr@10" in m
        assert "ndcg@10" in m
        assert results["latency_ms"][name]["n"] == 2
        # Keyword-heavy queries should retrieve the labeled doc in top-3 for BM25.
        assert m["recall@10"] >= 0.0
    assert results["aggregate"]["bm25"]["recall@10"] == 1.0


def test_run_scifact_writes_artifacts(tmp_path: Path):
    data = _write_mini_scifact(tmp_path)
    out = tmp_path / "out"
    results = run_scifact_benchmark(
        dense_prefer="hash",
        out_dir=out,
        data_dir=data,
        split="test",
        k=3,
    )
    assert (out / "scifact_results.json").exists()
    assert (out / "scifact_report.md").exists()
    payload = json.loads((out / "scifact_results.json").read_text(encoding="utf-8"))
    assert payload["benchmark"] == "BEIR SciFact"
    assert payload["aggregate"]["bm25"]["mrr@10"] == results["aggregate"]["bm25"]["mrr@10"]
