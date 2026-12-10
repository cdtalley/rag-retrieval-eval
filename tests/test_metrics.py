from rag_retrieval_eval.metrics import mrr, ndcg_at_k, recall_at_k, score_ranking


def test_recall_and_mrr():
    retrieved = ["a", "b", "c"]
    relevant = {"b", "c"}
    assert recall_at_k(retrieved, relevant, 1) == 0.0
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert mrr(retrieved, relevant) == 0.5


def test_ndcg_perfect_and_empty():
    graded = {"a": 3, "b": 1}
    assert ndcg_at_k(["a", "b"], graded, 2) == 1.0
    assert ndcg_at_k(["x", "y"], graded, 2) == 0.0
    assert ndcg_at_k(["a"], {}, 5) == 0.0


def test_score_ranking_keys():
    m = score_ranking(["a", "z"], {"a": 2})
    d = m.as_dict()
    assert d["mrr"] == 1.0
    assert d["recall@1"] == 1.0
    assert "ndcg@10" in d
