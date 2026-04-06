"""
Tests for pipeline/evaluate.py — RAGAS evaluation (no real API calls).

Run: cd backend && python -m pytest tests/test_evaluate.py -v
"""
import math
import pytest
import backend.pipeline.evaluator as mod
from backend.pipeline.evaluator import _safe


# ── _safe() helper ────────────────────────────────────────────────────────────

def test_safe_normal_float():
    assert _safe(0.75) == 0.75


def test_safe_rounds_to_three_decimals():
    assert _safe(0.123456) == 0.123


def test_safe_zero():
    assert _safe(0.0) == 0.0


def test_safe_one():
    assert _safe(1.0) == 1.0


def test_safe_none_returns_none():
    assert _safe(None) is None


def test_safe_nan_returns_none():
    assert _safe(math.nan) is None


def test_safe_string_returns_none():
    assert _safe("not a number") is None


def test_safe_integer():
    assert _safe(1) == 1.0


# ── evaluate() return shape ───────────────────────────────────────────────────
# Stub out everything that touches external APIs:
#   _get_llm, _get_embeddings, metric classes, and ragas_evaluate itself.

class _StubMetric:
    """No-op metric that passes ragas validation."""
    def __init__(self, *a, **kw): pass


def _mock_ragas_evaluate(scores_dict):
    class _Result:
        scores = [scores_dict]
    def _fn(**kwargs):
        return _Result()
    return _fn


@pytest.fixture(autouse=True)
def patch_all(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(mod, "_get_llm", lambda: None)
    monkeypatch.setattr(mod, "_get_embeddings", lambda: None)
    monkeypatch.setattr(mod, "AnswerRelevancy", _StubMetric)
    monkeypatch.setattr(mod, "ContextPrecision", _StubMetric)
    monkeypatch.setattr(mod, "Faithfulness", _StubMetric)


def test_evaluate_returns_required_keys(monkeypatch):
    monkeypatch.setattr(mod, "ragas_evaluate", _mock_ragas_evaluate(
        {"answer_relevancy": 0.85, "context_precision": 0.70, "faithfulness": 0.90}
    ))
    result = mod.evaluate("What is RAG?", "RAG is retrieval + generation.", [{"text": "ctx"}])
    for key in ("answer_relevance", "context_relevance", "groundedness", "ragas_score"):
        assert key in result


def test_evaluate_ragas_score_is_mean(monkeypatch):
    monkeypatch.setattr(mod, "ragas_evaluate", _mock_ragas_evaluate(
        {"answer_relevancy": 0.9, "context_precision": 0.6, "faithfulness": 0.3}
    ))
    result = mod.evaluate("q", "a", [{"text": "ctx"}])
    assert result["ragas_score"] == round((0.9 + 0.6 + 0.3) / 3, 3)


def test_evaluate_nan_score_treated_as_zero(monkeypatch):
    monkeypatch.setattr(mod, "ragas_evaluate", _mock_ragas_evaluate(
        {"answer_relevancy": math.nan, "context_precision": math.nan, "faithfulness": math.nan}
    ))
    result = mod.evaluate("q", "a", [{"text": "ctx"}])
    assert result["ragas_score"] == 0.0


def test_evaluate_context_relevance_mapped_from_context_precision(monkeypatch):
    monkeypatch.setattr(mod, "ragas_evaluate", _mock_ragas_evaluate(
        {"answer_relevancy": 0.5, "context_precision": 0.77, "faithfulness": 0.5}
    ))
    result = mod.evaluate("q", "a", [{"text": "ctx"}])
    assert result["context_relevance"] == 0.77


def test_evaluate_groundedness_mapped_from_faithfulness(monkeypatch):
    monkeypatch.setattr(mod, "ragas_evaluate", _mock_ragas_evaluate(
        {"answer_relevancy": 0.5, "context_precision": 0.5, "faithfulness": 0.88}
    ))
    result = mod.evaluate("q", "a", [{"text": "ctx"}])
    assert result["groundedness"] == 0.88


def test_evaluate_per_chunk_list_is_present(monkeypatch):
    monkeypatch.setattr(mod, "ragas_evaluate", _mock_ragas_evaluate(
        {"answer_relevancy": 0.5, "context_precision": 0.5, "faithfulness": 0.5}
    ))
    result = mod.evaluate("q", "a", [{"text": "ctx"}])
    assert "context_relevance_per_chunk" in result
    assert isinstance(result["context_relevance_per_chunk"], list)


def test_evaluate_handles_exception_gracefully(monkeypatch):
    def _explode(**kwargs):
        raise RuntimeError("API unavailable")
    monkeypatch.setattr(mod, "ragas_evaluate", _explode)
    result = mod.evaluate("q", "a", [{"text": "ctx"}])
    assert "error" in result
