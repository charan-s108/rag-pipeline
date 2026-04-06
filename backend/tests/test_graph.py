"""
Tests for the LangGraph pipeline graph (pipeline/graph.py + graph_nodes.py).

All tests use monkeypatch to stub external dependencies — no real API calls.

Run: cd backend && python -m pytest tests/test_graph.py -v
"""
import os
import pytest
from langchain_core.messages import AIMessage
import pipeline.graph_nodes as nodes_mod
import pipeline.transform as transform_mod
import pipeline.retrieve as retrieve_mod
import pipeline.rerank as rerank_mod
import pipeline.generate as generate_mod


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def patch_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")


SAMPLE_CHUNKS = [
    {"chunk_id": "c1", "text": "LangGraph is a graph-based orchestration framework.", "doc_id": "doc1", "score": 0.9, "vector_score": 0.9},
    {"chunk_id": "c2", "text": "LangChain provides standard LLM interfaces.", "doc_id": "doc1", "score": 0.8, "vector_score": 0.8},
]


def _base_state(**overrides):
    state = {
        "query": "What is LangGraph?",
        "top_k": 5,
        "deduplicate": False,
        "use_hyde": False,
        "rerank_method": "vector_score",
        "search_query": "What is LangGraph?",
        "transformed_query": None,
        "retrieved_chunks": SAMPLE_CHUNKS,
        "max_vector_score": 0.9,
        "reranked_chunks": SAMPLE_CHUNKS,
        "response": "",
        "citations": [],
        "tokens_in": 0,
        "tokens_out": 0,
        "confidence": 0.0,
        "is_relevant": True,
    }
    state.update(overrides)
    return state


# ── transform_node ─────────────────────────────────────────────────────────────

def test_transform_node_passthrough_when_hyde_disabled():
    state = _base_state(use_hyde=False, query="test query")
    result = nodes_mod.transform_node(state)
    assert result["search_query"] == "test query"
    assert result["transformed_query"] is None


def test_transform_node_calls_transform_when_hyde_enabled(monkeypatch):
    monkeypatch.setattr(
        nodes_mod.transform_mod, "transform_query",
        lambda q: {"original": q, "hypothetical": "A hypothetical passage.", "method": "HyDE"},
    )
    state = _base_state(use_hyde=True, query="What is RAG?")
    result = nodes_mod.transform_node(state)
    assert result["search_query"] == "A hypothetical passage."
    assert result["transformed_query"] == "A hypothetical passage."


def test_transform_node_search_query_equals_hypothetical(monkeypatch):
    monkeypatch.setattr(
        nodes_mod.transform_mod, "transform_query",
        lambda q: {"original": q, "hypothetical": "Generated passage.", "method": "HyDE"},
    )
    state = _base_state(use_hyde=True)
    result = nodes_mod.transform_node(state)
    assert result["search_query"] == result["transformed_query"]


# ── retrieve_node ──────────────────────────────────────────────────────────────

def test_retrieve_node_passes_search_query(monkeypatch):
    captured = {}

    def fake_retrieve(query, top_k, deduplicate):
        captured["query"] = query
        return {"results": SAMPLE_CHUNKS, "max_vector_score": 0.85, "is_relevant": True,
                "query_embedding_preview": [], "query_embedding_dims": 3072, "dedup_removed": 0}

    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve", fake_retrieve)
    state = _base_state(search_query="transformed query", top_k=3, deduplicate=True)
    nodes_mod.retrieve_node(state)
    assert captured["query"] == "transformed query"


def test_retrieve_node_returns_chunks_and_score(monkeypatch):
    monkeypatch.setattr(
        nodes_mod.retrieve_mod, "retrieve",
        lambda query, top_k, deduplicate: {
            "results": SAMPLE_CHUNKS, "max_vector_score": 0.88,
            "is_relevant": True, "query_embedding_preview": [],
            "query_embedding_dims": 3072, "dedup_removed": 0,
        },
    )
    result = nodes_mod.retrieve_node(_base_state())
    assert result["retrieved_chunks"] == SAMPLE_CHUNKS
    assert result["max_vector_score"] == 0.88


def test_retrieve_node_respects_top_k(monkeypatch):
    captured = {}

    def fake_retrieve(query, top_k, deduplicate):
        captured["top_k"] = top_k
        return {"results": [], "max_vector_score": 0.0, "is_relevant": False,
                "query_embedding_preview": [], "query_embedding_dims": 3072, "dedup_removed": 0}

    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve", fake_retrieve)
    nodes_mod.retrieve_node(_base_state(top_k=7))
    assert captured["top_k"] == 7


# ── rerank_node ────────────────────────────────────────────────────────────────

def test_rerank_node_uses_vector_score_by_default(monkeypatch):
    called = {}
    monkeypatch.setattr(nodes_mod.rerank_mod, "rerank_by_vector_score", lambda c: (called.update({"called": True}), c)[1])
    nodes_mod.rerank_node(_base_state(rerank_method="vector_score"))
    assert called.get("called")


def test_rerank_node_uses_llm_when_requested(monkeypatch):
    called = {}
    monkeypatch.setattr(nodes_mod.rerank_mod, "rerank_by_llm", lambda q, c: (called.update({"called": True}), c)[1])
    nodes_mod.rerank_node(_base_state(rerank_method="llm"))
    assert called.get("called")


def test_rerank_node_returns_reranked_chunks(monkeypatch):
    reranked = [{"chunk_id": "c1", "rerank_position": 1}]
    monkeypatch.setattr(nodes_mod.rerank_mod, "rerank_by_vector_score", lambda c: reranked)
    result = nodes_mod.rerank_node(_base_state())
    assert result["reranked_chunks"] == reranked


# ── generate_node (via _generate_fn) ──────────────────────────────────────────

def test_generate_fn_accumulates_tokens(monkeypatch):
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream", lambda query, chunks, max_vector_score: iter(["LangGraph ", "is ", "great [1]."]))
    result = nodes_mod._generate_fn(_base_state())
    assert result["response"] == "LangGraph is great [1]."


def test_generate_fn_extracts_citations(monkeypatch):
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream", lambda query, chunks, max_vector_score: iter(["Answer [1][2]."]))
    result = nodes_mod._generate_fn(_base_state())
    assert result["citations"] == [1, 2]


def test_generate_fn_ignores_out_of_range_citations(monkeypatch):
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream", lambda query, chunks, max_vector_score: iter(["Answer [1][99]."]))
    result = nodes_mod._generate_fn(_base_state())
    assert 99 not in result["citations"]


def test_generate_fn_confidence_low_when_not_relevant(monkeypatch):
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream", lambda query, chunks, max_vector_score: iter(["No relevant info."]))
    result = nodes_mod._generate_fn(_base_state(max_vector_score=0.10))
    assert result["confidence"] <= 0.30


def test_generate_fn_token_count_reflects_stream_length(monkeypatch):
    tokens = ["tok1", "tok2", "tok3"]
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream", lambda query, chunks, max_vector_score: iter(tokens))
    result = nodes_mod._generate_fn(_base_state())
    assert result["tokens_out"] == len(tokens)


# ── Full graph (invoke with all stages mocked) ─────────────────────────────────

def test_full_graph_produces_final_state(monkeypatch):
    """Run the compiled graph end-to-end with all external calls stubbed."""
    monkeypatch.setattr(nodes_mod.transform_mod, "transform_query",
                        lambda q: {"original": q, "hypothetical": q, "method": "HyDE"})
    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve",
                        lambda query, top_k, deduplicate: {
                            "results": SAMPLE_CHUNKS, "max_vector_score": 0.85,
                            "is_relevant": True, "query_embedding_preview": [],
                            "query_embedding_dims": 3072, "dedup_removed": 0,
                        })
    monkeypatch.setattr(nodes_mod.rerank_mod, "rerank_by_vector_score", lambda c: c)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score: iter(["LangGraph orchestrates nodes [1]."]))

    from pipeline.graph import build_pipeline_graph
    graph = build_pipeline_graph()
    state = {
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
    result = graph.invoke(state)

    assert "response" in result
    assert result["response"] == "LangGraph orchestrates nodes [1]."
    assert result["citations"] == [1]
    assert result["retrieved_chunks"] == SAMPLE_CHUNKS
    assert result["max_vector_score"] == 0.85


def test_full_graph_hyde_sets_search_query(monkeypatch):
    """When use_hyde=True the graph should use the hypothetical as search_query."""
    monkeypatch.setattr(nodes_mod.transform_mod, "transform_query",
                        lambda q: {"original": q, "hypothetical": "A hypothetical doc.", "method": "HyDE"})
    captured = {}

    def fake_retrieve(query, top_k, deduplicate):
        captured["query"] = query
        return {"results": [], "max_vector_score": 0.0, "is_relevant": False,
                "query_embedding_preview": [], "query_embedding_dims": 3072, "dedup_removed": 0}

    monkeypatch.setattr(nodes_mod.retrieve_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(nodes_mod.rerank_mod, "rerank_by_vector_score", lambda c: c)
    monkeypatch.setattr(nodes_mod.generate_mod, "generate_stream",
                        lambda query, chunks, max_vector_score: iter(["No context."]))

    from pipeline.graph import build_pipeline_graph
    graph = build_pipeline_graph()
    state = {
        "query": "original question",
        "top_k": 5, "deduplicate": False, "use_hyde": True,
        "rerank_method": "vector_score",
        "search_query": "original question",
        "transformed_query": None, "retrieved_chunks": [],
        "max_vector_score": 0.0, "reranked_chunks": [],
        "response": "", "citations": [], "tokens_in": 0,
        "tokens_out": 0, "confidence": 0.0, "is_relevant": False,
    }
    graph.invoke(state)
    assert captured["query"] == "A hypothetical doc."
