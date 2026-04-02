"""
Tests for pipeline/transform.py — HyDE query transformation (no API calls).

Run: cd backend && python -m pytest tests/test_transform.py -v
"""
import os
import pytest
import pipeline.transform as mod


class _FakeResponse:
    text = "Retrieval-Augmented Generation combines a retrieval step with a generative model."


class _FakeModels:
    def generate_content(self, **kwargs):
        return _FakeResponse()


class _FakeClient:
    models = _FakeModels()


@pytest.fixture(autouse=True)
def patch_env_and_client(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(mod.genai, "Client", lambda **kw: _FakeClient())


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
    class _EchoResp:
        text = "Passage: This is the answer."

    class _EchoModels:
        def generate_content(self, **kwargs):
            return _EchoResp()

    class _EchoClient:
        models = _EchoModels()

    monkeypatch.setattr(mod.genai, "Client", lambda **kw: _EchoClient())
    result = mod.transform_query("test")
    assert not result["hypothetical"].lower().startswith("passage:")
