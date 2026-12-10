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
    assert results["n_failure_cases"] == 1
    assert results["n_queries_scored"] >= 15
    fail = next(q for q in results["queries"] if q["failure_case"])
    assert fail["approaches"]["hybrid"]["grounded_answer"]["grounded"] is False
    # Metrics are in [0, 1]
    for m in results["aggregate"].values():
        for v in m.values():
            assert 0.0 <= v <= 1.0
