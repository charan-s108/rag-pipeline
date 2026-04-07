"""
End-to-end pipeline tests — full query flow with all external services stubbed.

Tests the complete path:  query → [HyDE] → retrieve → rerank → generate → response

No real Gemini API calls, no real Qdrant connection required.

Run: cd backend && PYTHONPATH=. python -m pytest tests/test_pipeline_e2e.py -v
"""
import pytest
import pipeline.graph_nodes as nodes_mod
import pipeline.transform as transform_mod
import pipeline.retrieve as retrieve_mod
import pipeline.rerank as rerank_mod
import pipeline.generate as generate_mod
from pipeline.graph import build_pipeline_graph


# ── Shared test data ──────────────────────────────────────────────────────────

CHUNKS = [
    {"chunk_id": "c1", "text": "LangGraph is a graph-based orchestration framework for LLM pipelines.",
     "doc_id": "doc1", "score": 0.9, "vector_score": 0.9},
    {"chunk_id": "c2", "text": "LangChain provides standard interfaces for working with LLMs.",
     "doc_id": "doc1", "score": 0.8, "vector_score": 0.8},
    {"chunk_id": "c3", "text": "Qdrant is a vector database optimised for nearest-neighbour search.",
     "doc_id": "doc2", "score": 0.7, "vector_score": 0.7},
]

_FAKE_RETRIEVE = {
    "results": CHUNKS,
    "max_vector_score": 0.9,
    "is_relevant": True,
    "query_embedding_preview": [],
    "query_embedding_dims": 3072,
    "dedup_removed": 0,
}

_INITIAL_STATE = {
    "query": "What is LangGraph?",
    "top_k": 5,
    "deduplicate": False,
    "use_hyde": False,
    "rerank_method": "vector_score",
    "search_query": "What is LangGraph?",
    "transformed_query": None,
    "retrieved_chunks": [],
    "max_vector_score": 0.0,
    "reranked_chunks": [],
    "response": "",
    "citations": [],
    "tokens_in": 0,
    "tokens_out": 0,
    "confidence": 0.0,
    "is_relevant": False,
}


@pytest.fixture(autouse=True)
def patch_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(transform_mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(generate_mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(rerank_mod, "wait_for_rate_limit", lambda: None)


@pytest.fixture()
def graph():
    return build_pipeline_graph()


# ── Basic end-to-end ──────────────────────────────────────────────────────────

def test_e2e_basic_query_produces_response(graph, monkeypatch):
    """Full pipeline with no HyDE, vector reranking, normal generation."""
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: _FAKE_RETRIEVE)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score:
                        iter(["LangGraph orchestrates LLM pipeline nodes [1]."]))

    state = dict(_INITIAL_STATE)
    result = graph.invoke(state)

    assert result["response"] == "LangGraph orchestrates LLM pipeline nodes [1]."
    assert result["citations"] == [1]
    assert result["retrieved_chunks"] == CHUNKS


def test_e2e_response_has_confidence(graph, monkeypatch):
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: _FAKE_RETRIEVE)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score: iter(["Answer [1]."]))

    result = graph.invoke(dict(_INITIAL_STATE))
    assert 0.0 < result["confidence"] <= 0.97


def test_e2e_response_has_max_vector_score(graph, monkeypatch):
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: _FAKE_RETRIEVE)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score: iter(["Answer."]))

    result = graph.invoke(dict(_INITIAL_STATE))
    assert result["max_vector_score"] == 0.9


# ── HyDE enabled ─────────────────────────────────────────────────────────────

def test_e2e_hyde_replaces_search_query(graph, monkeypatch):
    """When use_hyde=True the hypothetical text is used for retrieval."""
    captured = {}

    monkeypatch.setattr(nodes_mod.transform_mod, "transform_query",
                        lambda q: {"original": q, "hypothetical": "A hypothetical passage.", "method": "HyDE"})

    def fake_retrieve(query, top_k, deduplicate):
        captured["query"] = query
        return _FAKE_RETRIEVE

    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score: iter(["Answer."]))

    state = dict(_INITIAL_STATE, use_hyde=True)
    graph.invoke(state)
    assert captured["query"] == "A hypothetical passage."


def test_e2e_hyde_transformed_query_in_state(graph, monkeypatch):
    monkeypatch.setattr(nodes_mod.transform_mod, "transform_query",
                        lambda q: {"original": q, "hypothetical": "Generated passage.", "method": "HyDE"})
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: _FAKE_RETRIEVE)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score: iter(["Answer."]))

    state = dict(_INITIAL_STATE, use_hyde=True)
    result = graph.invoke(state)
    assert result["transformed_query"] == "Generated passage."


# ── LLM reranking ─────────────────────────────────────────────────────────────

def test_e2e_llm_rerank_reorders_chunks(graph, monkeypatch):
    """LLM rerank should change chunk order before generation."""
    reversed_chunks = list(reversed(CHUNKS))
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: _FAKE_RETRIEVE)
    monkeypatch.setattr(nodes_mod.rerank_mod, "rerank_by_llm",
                        lambda query, chunks: reversed_chunks)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score: iter(["Answer [1]."]))

    state = dict(_INITIAL_STATE, rerank_method="llm")
    result = graph.invoke(state)
    assert result["reranked_chunks"] == reversed_chunks


# ── Low relevance / out-of-scope ───────────────────────────────────────────────

def test_e2e_low_relevance_score_caps_confidence(graph, monkeypatch):
    """max_vector_score below threshold → confidence should be capped at 0.30."""
    low_score_retrieve = dict(_FAKE_RETRIEVE, max_vector_score=0.15, is_relevant=False)
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: low_score_retrieve)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score: iter(["No relevant info."]))

    result = graph.invoke(dict(_INITIAL_STATE))
    assert result["confidence"] <= 0.30


def test_e2e_empty_retrieval_gives_zero_citations(graph, monkeypatch):
    empty_retrieve = dict(_FAKE_RETRIEVE, results=[], max_vector_score=0.0)
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: empty_retrieve)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score: iter(["I don't know."]))

    result = graph.invoke(dict(_INITIAL_STATE))
    assert result["citations"] == []


# ── Citation extraction ───────────────────────────────────────────────────────

def test_e2e_multiple_citations_extracted(graph, monkeypatch):
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: _FAKE_RETRIEVE)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score:
                        iter(["LangGraph [1] uses LangChain [2]. Qdrant [3] stores vectors."]))

    result = graph.invoke(dict(_INITIAL_STATE))
    assert result["citations"] == [1, 2, 3]


def test_e2e_out_of_range_citations_ignored(graph, monkeypatch):
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: _FAKE_RETRIEVE)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score:
                        iter(["Answer [1][50]."]))  # [50] beyond 3 chunks

    result = graph.invoke(dict(_INITIAL_STATE))
    assert 50 not in result["citations"]
    assert 1 in result["citations"]


# ── State completeness ────────────────────────────────────────────────────────

def test_e2e_final_state_has_all_required_keys(graph, monkeypatch):
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: _FAKE_RETRIEVE)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score: iter(["Answer [1]."]))

    result = graph.invoke(dict(_INITIAL_STATE))
    for key in ("response", "citations", "confidence", "is_relevant",
                "retrieved_chunks", "reranked_chunks", "max_vector_score",
                "tokens_in", "tokens_out"):
        assert key in result, f"Missing key in final state: {key}"
