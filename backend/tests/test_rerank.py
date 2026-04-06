"""
Tests for pipeline/rerank.py — vector score and LLM reranking.

Run: cd backend && python -m pytest tests/test_rerank.py -v
"""
import os
import pytest
from langchain_core.messages import AIMessage
import pipeline.rerank as mod
from pipeline.rerank import rerank_by_vector_score


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_chunks(scores):
    return [
        {"chunk_id": f"c{i}", "text": f"chunk text {i}", "score": 0.5, "vector_score": s}
        for i, s in enumerate(scores)
    ]


class _FakeLLM:
    """Stub ChatGoogleGenerativeAI — returns a fixed AIMessage on invoke()."""

    def __init__(self, text):
        self._text = text

    def invoke(self, messages, **kwargs):
        return AIMessage(content=self._text)


@pytest.fixture(autouse=True)
def patch_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")


# ── rerank_by_vector_score ────────────────────────────────────────────────────

def test_vector_rerank_orders_by_score_descending():
    chunks = _make_chunks([0.3, 0.9, 0.6])
    result = rerank_by_vector_score(chunks)
    scores = [c["vector_score"] for c in result]
    assert scores == sorted(scores, reverse=True)


def test_vector_rerank_assigns_rerank_position():
    chunks = _make_chunks([0.2, 0.8])
    result = rerank_by_vector_score(chunks)
    assert result[0]["rerank_position"] == 1
    assert result[1]["rerank_position"] == 2


def test_vector_rerank_sets_method():
    chunks = _make_chunks([0.5, 0.7])
    result = rerank_by_vector_score(chunks)
    for c in result:
        assert c["rerank_method"] == "vector_score"


def test_vector_rerank_empty_input():
    assert rerank_by_vector_score([]) == []


def test_vector_rerank_single_chunk():
    chunks = _make_chunks([0.5])
    result = rerank_by_vector_score(chunks)
    assert len(result) == 1
    assert result[0]["rerank_position"] == 1


def test_vector_rerank_equal_scores_preserves_all():
    chunks = _make_chunks([0.5, 0.5, 0.5])
    result = rerank_by_vector_score(chunks)
    assert len(result) == 3


def test_vector_rerank_missing_score_treated_as_zero():
    chunks = [{"chunk_id": "x", "text": "t", "score": 0.5}]
    result = rerank_by_vector_score(chunks)
    assert result[0]["rerank_position"] == 1


# ── rerank_by_llm ─────────────────────────────────────────────────────────────

def test_llm_rerank_reorders_by_llm_output(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("[3, 1, 2]"))
    chunks = _make_chunks([0.9, 0.8, 0.7])
    result = mod.rerank_by_llm("query", chunks)
    assert result[0]["chunk_id"] == "c2"
    assert result[1]["chunk_id"] == "c0"
    assert result[2]["chunk_id"] == "c1"


def test_llm_rerank_sets_method_to_llm(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("[1, 2]"))
    chunks = _make_chunks([0.5, 0.4])
    result = mod.rerank_by_llm("query", chunks)
    assert all(c["rerank_method"] == "llm" for c in result)


def test_llm_rerank_fallback_on_bad_output(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("Sorry, cannot rank."))
    chunks = _make_chunks([0.3, 0.9])
    result = mod.rerank_by_llm("query", chunks)
    assert result[0]["vector_score"] >= result[1]["vector_score"]


def test_llm_rerank_empty_returns_empty(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("[1]"))
    assert mod.rerank_by_llm("query", []) == []


def test_llm_rerank_fills_missing_indices(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("[1]"))
    chunks = _make_chunks([0.5, 0.4, 0.3])
    result = mod.rerank_by_llm("query", chunks)
    assert len(result) == 3
