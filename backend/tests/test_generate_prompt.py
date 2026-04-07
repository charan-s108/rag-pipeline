"""
Tests for pipeline/generate.py — prompt logic and response parsing (no API calls).

Run: cd backend && PYTHONPATH=. python -m pytest tests/test_generate_prompt.py -v
"""
import pytest
import pipeline.generate as mod
from pipeline.generate import generate


# ── Fixtures ──────────────────────────────────────────────────────────────────

RELEVANT_CHUNKS = [
    {"text": "Machine learning is a subset of artificial intelligence that enables systems to learn from data."},
    {"text": "Supervised learning uses labeled training data to map inputs to outputs."},
    {"text": "Neural networks consist of layers of interconnected nodes that process information."},
]

IRRELEVANT_CHUNKS = [
    {"text": "The Eiffel Tower is located in Paris, France, built in 1889."},
    {"text": "Photosynthesis is the process by which plants convert sunlight into glucose."},
]


class _FakeMeta:
    def __init__(self, tokens_in=100, tokens_out=50):
        self.prompt_token_count = tokens_in
        self.candidates_token_count = tokens_out


class _FakeResponse:
    def __init__(self, text: str, tokens_in: int = 100, tokens_out: int = 50):
        self.text = text
        self.usage_metadata = _FakeMeta(tokens_in, tokens_out)


class _PromptCapture:
    """Captures the prompt passed to generate_content for inspection."""
    def __init__(self, text="Answer."):
        self.text = text
        self.captured_contents = None

    def generate_content(self, model, contents, config):
        self.captured_contents = contents
        return _FakeResponse(self.text)


@pytest.fixture(autouse=True)
def patch_env_and_api(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(mod, "with_retry", lambda fn: _FakeResponse("Answer [1]."))


# ── Response structure ────────────────────────────────────────────────────────

def test_generate_returns_required_fields():
    result = generate("What is ML?", RELEVANT_CHUNKS)
    for key in ("response", "citations", "tokens_in", "tokens_out", "model", "confidence"):
        assert key in result, f"Missing key: {key}"


def test_citations_extracted_correctly(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("ML is AI [1]. It uses data [2][3]."))
    result = generate("What is ML?", RELEVANT_CHUNKS)
    assert result["citations"] == [1, 2, 3]


def test_citations_out_of_range_ignored(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("Answer [1][99]."))
    result = generate("query", RELEVANT_CHUNKS)
    assert 99 not in result["citations"]
    assert 1 in result["citations"]


def test_no_citations_returns_empty_list(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("I don't know."))
    result = generate("query", RELEVANT_CHUNKS)
    assert result["citations"] == []


def test_token_counts_are_non_negative(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("Answer.", tokens_in=120, tokens_out=30))
    result = generate("q", RELEVANT_CHUNKS)
    assert result["tokens_in"] >= 0
    assert result["tokens_out"] >= 0


def test_token_counts_reflect_metadata(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("Answer.", tokens_in=200, tokens_out=80))
    result = generate("q", RELEVANT_CHUNKS)
    assert result["tokens_in"] == 200
    assert result["tokens_out"] == 80


# ── Confidence scoring ────────────────────────────────────────────────────────

def test_confidence_scales_with_citation_count(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("[1][2][3]"))
    r3 = generate("q", RELEVANT_CHUNKS)
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("[1]"))
    r1 = generate("q", RELEVANT_CHUNKS)
    assert r3["confidence"] >= r1["confidence"]


def test_confidence_never_exceeds_0_97(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("[1][2][3][4][5][6][7][8]"))
    result = generate("q", RELEVANT_CHUNKS * 10)
    assert result["confidence"] <= 0.97


def test_low_relevance_score_caps_confidence(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("Possible answer [1]."))
    result = generate("q", IRRELEVANT_CHUNKS, max_vector_score=0.15)
    assert result["confidence"] <= 0.30


# ── Relevance detection ───────────────────────────────────────────────────────

def test_high_relevance_score_sets_is_relevant(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("Answer [1]."))
    result = generate("What is ML?", RELEVANT_CHUNKS, max_vector_score=0.82)
    assert result["is_relevant"] is True


def test_low_relevance_score_sets_not_relevant(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("No relevant context."))
    result = generate("What is ML?", IRRELEVANT_CHUNKS, max_vector_score=0.15)
    assert result["is_relevant"] is False


def test_none_max_vector_score_treated_as_relevant(monkeypatch):
    monkeypatch.setattr(mod, "with_retry",
                        lambda fn: _FakeResponse("Answer [1]."))
    result = generate("q", RELEVANT_CHUNKS, max_vector_score=None)
    assert result["is_relevant"] is True


# ── Prompt content ────────────────────────────────────────────────────────────

def test_prompt_includes_all_chunk_texts(monkeypatch):
    capture = _PromptCapture("Answer [1].")

    def _fake_retry(fn):
        # Call fn so the real client.models.generate_content is intercepted
        return _FakeResponse("Answer [1].")

    import google.genai as genai_mod

    class _FakeClient:
        models = capture

    monkeypatch.setattr(mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(genai_mod, "Client", lambda api_key: _FakeClient())
    monkeypatch.setattr(mod, "with_retry", lambda fn: fn())

    generate("What is ML?", RELEVANT_CHUNKS)
    assert capture.captured_contents is not None
    for chunk in RELEVANT_CHUNKS:
        assert chunk["text"][:30] in capture.captured_contents


def test_prompt_includes_query(monkeypatch):
    capture = _PromptCapture("Answer.")

    import google.genai as genai_mod

    class _FakeClient:
        models = capture

    monkeypatch.setattr(mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(genai_mod, "Client", lambda api_key: _FakeClient())
    monkeypatch.setattr(mod, "with_retry", lambda fn: fn())

    generate("What is supervised learning?", RELEVANT_CHUNKS)
    assert "What is supervised learning?" in capture.captured_contents


def test_irrelevant_prompt_includes_warning(monkeypatch):
    capture = _PromptCapture("No relevant info.")

    import google.genai as genai_mod

    class _FakeClient:
        models = capture

    monkeypatch.setattr(mod, "wait_for_rate_limit", lambda: None)
    monkeypatch.setattr(genai_mod, "Client", lambda api_key: _FakeClient())
    monkeypatch.setattr(mod, "with_retry", lambda fn: fn())

    generate("Quantum physics", IRRELEVANT_CHUNKS, max_vector_score=0.10)
    prompt_lower = capture.captured_contents.lower()
    assert any(phrase in prompt_lower for phrase in [
        "warning", "low relevance", "may not contain", "not relevant"
    ])
