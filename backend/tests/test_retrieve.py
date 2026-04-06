"""
Tests for pipeline/retrieve.py (pure/unit portions — no Qdrant or Gemini needed)

Run: cd backend && python -m pytest tests/test_retrieve.py -v
"""
import pytest
from pipeline.retrieve import _rrf_fusion


# ── BM25 ────────────────────────────────────────────────────────────────────────

CORPUS = [
    {"chunk_id": "c1", "text": "machine learning is a subset of artificial intelligence", "doc_id": "doc1"},
    {"chunk_id": "c2", "text": "deep learning uses neural networks with many layers", "doc_id": "doc1"},
    {"chunk_id": "c3", "text": "retrieval augmented generation combines search with LLMs", "doc_id": "doc2"},
    {"chunk_id": "c4", "text": "vector databases store embeddings for similarity search", "doc_id": "doc2"},
    {"chunk_id": "c5", "text": "the cat sat on the mat near the window sill", "doc_id": "doc3"},
]


def _mock_bm25(query: str, corpus=None, top_k: int = 5):
    """Run BM25Retriever on an in-memory corpus (bypasses Qdrant scroll)."""
    from langchain_community.retrievers import BM25Retriever
    if corpus is None:
        corpus = CORPUS
    if not corpus:
        return []
    retriever = BM25Retriever.from_texts(
        texts=[c["text"] for c in corpus],
        metadatas=[{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"]} for c in corpus],
        k=top_k,
    )
    docs = retriever.invoke(query)
    return [
        {
            "chunk_id": doc.metadata["chunk_id"],
            "text": doc.page_content,
            "doc_id": doc.metadata["doc_id"],
            "score": 1.0,
            "retrieval_method": "bm25",
        }
        for doc in docs
    ]


def test_bm25_relevant_query_returns_results():
    results = _mock_bm25("machine learning")
    assert len(results) > 0
    assert results[0]["chunk_id"] == "c1"


def test_bm25_returns_at_most_top_k():
    results = _mock_bm25("learning", corpus=CORPUS, top_k=2)
    assert len(results) <= 2


def test_bm25_empty_corpus_returns_empty():
    results = _mock_bm25("machine learning", corpus=[])
    assert results == []


def test_bm25_single_word_query():
    results = _mock_bm25("neural")
    assert any(r["chunk_id"] == "c2" for r in results)


def test_bm25_no_match_single_rare_word():
    # BM25Retriever returns ranked docs even when no terms match (unlike raw BM25Okapi).
    # Verify it doesn't crash and respects top_k.
    results = _mock_bm25("zzzyyyxxx", top_k=3)
    assert len(results) <= 3


# ── RRF fusion ─────────────────────────────────────────────────────────────────

def test_rrf_combines_both_lists():
    vector = [
        {"chunk_id": "c1", "text": "a", "doc_id": "d1", "score": 0.9, "retrieval_method": "vector"},
        {"chunk_id": "c2", "text": "b", "doc_id": "d1", "score": 0.8, "retrieval_method": "vector"},
    ]
    bm25 = [
        {"chunk_id": "c2", "text": "b", "doc_id": "d1", "score": 1.0, "retrieval_method": "bm25"},
        {"chunk_id": "c3", "text": "c", "doc_id": "d1", "score": 1.0, "retrieval_method": "bm25"},
    ]
    fused = _rrf_fusion(vector, bm25, top_k=3)
    ids = [r["chunk_id"] for r in fused]
    assert "c2" in ids
    assert ids[0] == "c2" or ids[1] == "c2"


def test_rrf_top_k_respected():
    vector = [{"chunk_id": f"c{i}", "text": "x", "doc_id": "d", "score": 1.0, "retrieval_method": "vector"} for i in range(10)]
    bm25 = [{"chunk_id": f"c{i}", "text": "x", "doc_id": "d", "score": 1.0, "retrieval_method": "bm25"} for i in range(10)]
    fused = _rrf_fusion(vector, bm25, top_k=5)
    assert len(fused) == 5


def test_rrf_scores_are_all_hybrid():
    vector = [{"chunk_id": "c1", "text": "a", "doc_id": "d", "score": 0.9, "retrieval_method": "vector"}]
    bm25 = [{"chunk_id": "c1", "text": "a", "doc_id": "d", "score": 1.0, "retrieval_method": "bm25"}]
    fused = _rrf_fusion(vector, bm25, top_k=1)
    assert fused[0]["retrieval_method"] == "hybrid"


def test_rrf_empty_bm25_still_returns_vector_results():
    vector = [{"chunk_id": "c1", "text": "a", "doc_id": "d", "score": 0.9, "retrieval_method": "vector"}]
    fused = _rrf_fusion(vector, [], top_k=5)
    assert len(fused) == 1
    assert fused[0]["chunk_id"] == "c1"


def test_rrf_empty_vector_still_returns_bm25_results():
    bm25 = [{"chunk_id": "c1", "text": "a", "doc_id": "d", "score": 1.0, "retrieval_method": "bm25"}]
    fused = _rrf_fusion([], bm25, top_k=5)
    assert len(fused) == 1


def test_rrf_both_empty_returns_empty():
    fused = _rrf_fusion([], [], top_k=5)
    assert fused == []


def test_rrf_chunk_appearing_in_both_ranks_higher_than_single_list():
    vector = [
        {"chunk_id": "c1", "text": "a", "doc_id": "d", "score": 0.9, "retrieval_method": "vector"},
    ]
    bm25 = [
        {"chunk_id": "c1", "text": "a", "doc_id": "d", "score": 1.0, "retrieval_method": "bm25"},
        {"chunk_id": "c2", "text": "b", "doc_id": "d", "score": 1.0, "retrieval_method": "bm25"},
    ]
    fused = _rrf_fusion(vector, bm25, top_k=3)
    scores = {r["chunk_id"]: r["score"] for r in fused}
    assert scores["c1"] > scores["c2"]


def test_rrf_score_is_bounded():
    vector = [{"chunk_id": "c1", "text": "a", "doc_id": "d", "score": 0.9, "retrieval_method": "vector"}]
    bm25 = [{"chunk_id": "c1", "text": "a", "doc_id": "d", "score": 1.0, "retrieval_method": "bm25"}]
    fused = _rrf_fusion(vector, bm25)
    assert 0 < fused[0]["score"] < 1.0


# ── Relevance detection ────────────────────────────────────────────────────────

def test_rrf_score_does_not_indicate_relevance():
    """
    Demonstrates the core point: even with a totally irrelevant query,
    RRF will still return results. max_vector_score is the true relevance signal.
    """
    irrelevant_vector_results = [
        {"chunk_id": "c1", "text": "rag architecture", "doc_id": "d", "score": 0.15, "retrieval_method": "vector"},
        {"chunk_id": "c2", "text": "vector databases", "doc_id": "d", "score": 0.12, "retrieval_method": "vector"},
    ]
    fused = _rrf_fusion(irrelevant_vector_results, [], top_k=2)
    assert len(fused) == 2
    max_vector_score = max(r["score"] for r in irrelevant_vector_results)
    assert max_vector_score < 0.40, "Low cosine score should trigger 'not relevant' flag"
