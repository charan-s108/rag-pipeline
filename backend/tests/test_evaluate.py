"""
Tests for pipeline/evaluator.py — Gemini LLM-as-a-Judge evaluation.

All tests stub out the Gemini API call so no real API calls are made.
Run: cd backend && PYTHONPATH=. python -m pytest tests/test_evaluate.py -v
"""
import json
import pytest
import importlib

import pipeline.evaluator as mod


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fake_response(scores: dict):
    """Return a mock genai response whose .text is a JSON string of scores."""
    class _Meta:
        pass
    class _Response:
        text = json.dumps(scores)
    return _Response()


@pytest.fixture(autouse=True)
def patch_env_and_client(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")


# ── Return shape ──────────────────────────────────────────────────────────────

def test_evaluate_returns_required_keys(monkeypatch):
    scores = {"answer_relevance": 0.85, "groundedness": 0.90, "context_relevance": 0.70,
              "per_chunk_relevance": [1]}

    monkeypatch.setattr(mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(mod, "with_retry", lambda fn: _fake_response(scores))

    result = mod.evaluate("What is RAG?", "RAG is retrieval + generation.", [{"text": "ctx"}])
    for key in ("answer_relevance", "context_relevance", "groundedness", "eval_score"):
        assert key in result, f"Missing key: {key}"


def test_eval_score_is_mean(monkeypatch):
    scores = {"answer_relevance": 0.9, "groundedness": 0.3, "context_relevance": 0.6,
              "per_chunk_relevance": [1]}

    monkeypatch.setattr(mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(mod, "with_retry", lambda fn: _fake_response(scores))

    result = mod.evaluate("q", "a", [{"text": "ctx"}])
    assert result["eval_score"] == round((0.9 + 0.6 + 0.3) / 3, 3)


def test_per_chunk_relevance_is_list(monkeypatch):
    scores = {"answer_relevance": 0.8, "groundedness": 0.8, "context_relevance": 0.8,
              "per_chunk_relevance": [1, 0]}

    monkeypatch.setattr(mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(mod, "with_retry", lambda fn: _fake_response(scores))

    result = mod.evaluate("q", "a", [{"text": "c1"}, {"text": "c2"}])
    assert isinstance(result["context_relevance_per_chunk"], list)
    assert result["context_relevance_per_chunk"] == [1, 0]


def test_evaluate_handles_exception_gracefully(monkeypatch):
    def _explode(fn):
        raise RuntimeError("API unavailable")

    monkeypatch.setattr(mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(mod, "with_retry", _explode)

    result = mod.evaluate("q", "a", [{"text": "ctx"}])
    assert "error" in result
    assert result["eval_score"] == 0.0


def test_evaluate_no_ragas_score_key(monkeypatch):
    """Ensure the old 'ragas_score' key is gone."""
    scores = {"answer_relevance": 0.5, "groundedness": 0.5, "context_relevance": 0.5,
              "per_chunk_relevance": [1]}

    monkeypatch.setattr(mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(mod, "with_retry", lambda fn: _fake_response(scores))

    result = mod.evaluate("q", "a", [{"text": "ctx"}])
    assert "ragas_score" not in result
