"""
Tests for pipeline/transform.py — HyDE query transformation (no API calls).

Run: cd backend && python -m pytest tests/test_transform.py -v
"""
import os
import pytest
from langchain_core.messages import AIMessage
import pipeline.transform as mod


class _FakeLLM:
    """Minimal ChatModel stub — returns a fixed AIMessage on invoke()."""

    def __init__(self, text="Retrieval-Augmented Generation combines a retrieval step with a generative model."):
        self._text = text

    def invoke(self, messages, **kwargs):
        return AIMessage(content=self._text)


@pytest.fixture(autouse=True)
def patch_env_and_llm(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM())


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


def test_transform_hypothetical_is_nonempty():
    result = mod.transform_query("Explain embeddings")
    assert len(result["hypothetical"]) > 0


def test_transform_strips_passage_label(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("Passage: This is the answer."))
    result = mod.transform_query("test")
    assert not result["hypothetical"].lower().startswith("passage:")
