from rag_retrieval_eval.chunking import chunk_documents
from rag_retrieval_eval.corpus import load_documents
from rag_retrieval_eval.evaluate import Pipeline, evaluate_pipeline
from rag_retrieval_eval.grounding import ground_answer


def test_grounding_failure_refuses():
    chunks = chunk_documents(load_documents())
    by_id = {c.chunk_id: c for c in chunks}
    ans = ground_answer(
        "What is the lab guest Wi-Fi password?",
        [chunks[0].chunk_id],
        by_id,
        failure_case=True,
    )
    assert ans.grounded is False
    assert ans.citations == []
    assert "cannot answer" in ans.answer.lower() or "Refusing" in ans.answer


def test_grounding_cites_chunk():
    chunks = chunk_documents(load_documents())
    by_id = {c.chunk_id: c for c in chunks}
    cal = [c for c in chunks if c.doc_id == "doc_calibration"]
    ans = ground_answer(
        "What TIC CV% threshold marks an instrument UNHEALTHY?",
        [c.chunk_id for c in cal],
        by_id,
        relevant={cal[0].chunk_id: 3},
    )
    assert ans.citations
    assert all(cid in by_id for cid in ans.citations)
    assert "[" in ans.answer and "]" in ans.answer


def test_evaluate_pipeline_hash_has_three_approaches():
    pipe = Pipeline.build(dense_prefer="hash")
    results = evaluate_pipeline(pipe, k=10)
    assert set(results["aggregate"]) == {"bm25", "dense", "hybrid"}
    assert results["n_failure_cases"] >= 2
    assert results["n_queries_scored"] >= 25
    fails = [q for q in results["queries"] if q["failure_case"]]
    assert fails
    for fail in fails:
        assert fail["approaches"]["hybrid"]["grounded_answer"]["grounded"] is False
    # Metrics are in [0, 1]
    for m in results["aggregate"].values():
        for v in m.values():
            assert 0.0 <= v <= 1.0


def test_adversarial_queries_are_not_saturated():
    """Superseded drafts share jargon with the SOPs, so rank metrics must move off 1.0."""
    pipe = Pipeline.build(dense_prefer="hash")
    results = evaluate_pipeline(pipe, k=10)
    adversarial = [q for q in results["queries"] if q["kind"] == "adversarial"]
    assert len(adversarial) >= 8
    mrrs = [results["aggregate"][name]["mrr"] for name in ("bm25", "dense", "hybrid")]
    assert min(mrrs) < 0.95, mrrs
    # At least one lexical trap must pull BM25's top hit off the labeled SOP.
    bm25_misses = 0
    for q in adversarial:
        top = q["approaches"]["bm25"]["hits"][0]["chunk_id"]
        if top not in q["relevant"]:
            bm25_misses += 1
    assert bm25_misses >= 3, bm25_misses
