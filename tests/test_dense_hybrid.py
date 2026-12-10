from rag_retrieval_eval.bm25 import BM25Index, ScoredChunk
from rag_retrieval_eval.chunking import chunk_documents
from rag_retrieval_eval.corpus import load_documents
from rag_retrieval_eval.dense import DenseIndex, HashEmbedder
from rag_retrieval_eval.hybrid import HybridIndex, rrf_fuse


def test_hash_embedder_deterministic():
    e = HashEmbedder()
    a = e.embed(["rolling signal variability"])
    b = e.embed(["rolling signal variability"])
    assert (a == b).all()
    assert abs((a**2).sum() ** 0.5 - 1.0) < 1e-6


def test_dense_hash_index_search():
    chunks = chunk_documents(load_documents())
    index = DenseIndex.build(chunks, prefer="hash")
    assert index.backend == "hashed-char-trigram-projection"
    hits = index.search("TIC CV% calibration gate", k=5)
    assert len(hits) == 5
    assert hits[0].score >= hits[-1].score


def test_rrf_and_hybrid():
    chunks = chunk_documents(load_documents())
    bm25 = BM25Index(chunks)
    dense = DenseIndex.build(chunks, prefer="hash")
    hybrid = HybridIndex(bm25, dense)
    hits = hybrid.search("plasma storage temperature after receipt", k=5)
    assert len(hits) == 5
    assert hits[0].rank == 1

    fused = rrf_fuse(
        [
            [ScoredChunk("a", 1.0, 1), ScoredChunk("b", 0.5, 2)],
            [ScoredChunk("b", 0.9, 1), ScoredChunk("c", 0.1, 2)],
        ],
        k=3,
    )
    assert {h.chunk_id for h in fused} == {"a", "b", "c"}
    assert fused[0].chunk_id == "b"
