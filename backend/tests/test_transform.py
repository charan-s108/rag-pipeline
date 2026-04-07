"""
Tests for pipeline/transform.py — HyDE query transformation (no API calls).

Run: cd backend && PYTHONPATH=. python -m pytest tests/test_transform.py -v
"""
import pytest
import pipeline.transform as mod


# ── Shared fake response ──────────────────────────────────────────────────────

class _FakeResponse:
    def __init__(self, text="Retrieval-Augmented Generation combines retrieval with a language model."):
        self.text = text


@pytest.fixture(autouse=True)
def patch_env_and_api(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(mod, "with_retry", lambda fn: _FakeResponse())


# ── Return shape ──────────────────────────────────────────────────────────────

def test_transform_returns_expected_keys():
    result = mod.transform_query("What is RAG?")
    assert "original" in result
    assert "hypothetical" in result
    assert "method" in result


def test_transform_original_is_preserved():
    result = mod.transform_query("What is RAG?")
    assert result["original"] == "What is RAG?"


def test_transform_method_is_hyde():
    result = mod.transform_query("any query")
    assert result["method"] == "HyDE"


def test_transform_hypothetical_is_nonempty(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("Some generated hypothetical passage."))
    result = mod.transform_query("Explain embeddings")
    assert len(result["hypothetical"]) > 0


def test_transform_strips_passage_prefix(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("Passage: This is the answer."))
    result = mod.transform_query("test")
    assert not result["hypothetical"].lower().startswith("passage:")


def test_transform_strips_leading_whitespace(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("   Passage: Trimmed text."))
    result = mod.transform_query("test")
    assert not result["hypothetical"].startswith(" ")


def test_transform_empty_response_gives_empty_hypothetical(monkeypatch):
    monkeypatch.setattr(mod, "with_retry", lambda fn: _FakeResponse(""))
    result = mod.transform_query("test")
    assert result["hypothetical"] == ""


def test_transform_none_text_gives_empty_hypothetical(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: type("R", (), {"text": None})())
    result = mod.transform_query("test")
    assert result["hypothetical"] == ""
