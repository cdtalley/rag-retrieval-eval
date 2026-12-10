from rag_retrieval_eval.bm25 import BM25Index, tokenize
from rag_retrieval_eval.chunking import chunk_documents, resolve_relevance
from rag_retrieval_eval.corpus import Document, load_documents
from rag_retrieval_eval.queries import load_queries


def test_tokenize_basic():
    assert "tic" in tokenize("TIC CV% is 8.0")


def test_chunk_documents_labeled_synthetic():
    chunks = chunk_documents(load_documents())
    assert len(chunks) >= len(load_documents())
    assert all(c.text.startswith("[SYNTHETIC]") for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_resolve_relevance_failure_empty():
    chunks = chunk_documents(load_documents())
    queries = load_queries()
    rel = resolve_relevance(queries, chunks)
    fail = next(q for q in queries if q.failure_case)
    assert rel[fail.query_id] == {}
    scored = [q for q in queries if not q.failure_case]
    assert all(rel[q.query_id] for q in scored)


def test_bm25_ranks_exact_jargon():
    docs = [
        Document("a", "Alpha", "TIC CV% threshold is 8.0 percent for UNHEALTHY."),
        Document("b", "Beta", "Solvent waste cans are labeled by hazard class."),
    ]
    chunks = chunk_documents(docs, chunk_size=200, overlap=0)
    index = BM25Index(chunks)
    hits = index.search("TIC CV% UNHEALTHY threshold", k=2)
    assert hits[0].chunk_id.startswith("a#")
