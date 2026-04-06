"""
Tests for generate.py prompt logic (no API calls — patches ChatGoogleGenerativeAI).

Run: cd backend && python -m pytest tests/test_generate_prompt.py -v
"""
import pytest
from langchain_core.messages import AIMessage
import pipeline.generate as mod
from pipeline.generate import generate


RELEVANT_CHUNKS = [
    {"text": "Machine learning is a subset of artificial intelligence that enables systems to learn from data."},
    {"text": "Supervised learning uses labeled training data to map inputs to outputs."},
    {"text": "Neural networks consist of layers of interconnected nodes that process information."},
]

IRRELEVANT_CHUNKS = [
    {"text": "The Eiffel Tower is located in Paris, France, built in 1889."},
    {"text": "Photosynthesis is the process by which plants convert sunlight into glucose."},
]


class _FakeLLM:
    """Stub ChatGoogleGenerativeAI — returns a fixed AIMessage on invoke()."""

    def __init__(self, text: str, input_tokens: int = 100, output_tokens: int = 50):
        self._text = text
        self._meta = {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens}

    def invoke(self, messages, **kwargs):
        return AIMessage(content=self._text, usage_metadata=self._meta)


class _CaptureLLM(_FakeLLM):
    """Like _FakeLLM but records the prompt passed to invoke()."""

    def __init__(self, text: str):
        super().__init__(text)
        self.captured_prompt: str = ""

    def invoke(self, messages, **kwargs):
        self.captured_prompt = messages[0].content
        return AIMessage(content=self._text)


@pytest.fixture(autouse=True)
def patch_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")


# ── Response structure ──────────────────────────────────────────────────────────

def test_generate_returns_required_fields(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("Answer [1]."))
    result = generate("What is ML?", RELEVANT_CHUNKS)
    assert "response" in result
    assert "citations" in result
    assert "tokens_in" in result
    assert "tokens_out" in result
    assert "model" in result
    assert "confidence" in result


def test_citations_are_extracted_correctly(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("ML is AI [1]. It uses data [2][3]."))
    result = generate("What is ML?", RELEVANT_CHUNKS)
    assert result["citations"] == [1, 2, 3]


def test_citations_out_of_range_are_ignored(monkeypatch):
    """Citation [99] should not appear when there are only 3 chunks."""
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("Answer [1][99]."))
    result = generate("query", RELEVANT_CHUNKS)
    assert 99 not in result["citations"]
    assert 1 in result["citations"]


def test_no_citations_in_response(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("I don't know."))
    result = generate("query", RELEVANT_CHUNKS)
    assert result["citations"] == []


def test_confidence_scales_with_citation_count(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("[1][2][3]"))
    r3 = generate("q", RELEVANT_CHUNKS)
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("[1]"))
    r1 = generate("q", RELEVANT_CHUNKS)
    assert r3["confidence"] >= r1["confidence"]


def test_confidence_never_exceeds_0_97(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("[1][2][3][4][5][6][7][8][9][10]"))
    result = generate("q", RELEVANT_CHUNKS * 10)
    assert result["confidence"] <= 0.97


def test_token_counts_are_non_negative(monkeypatch):
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM("Answer."))
    result = generate("q", RELEVANT_CHUNKS)
    assert result["tokens_in"] >= 0
    assert result["tokens_out"] >= 0


# ── Irrelevant context detection ───────────────────────────────────────────────

def test_low_relevance_score_triggers_no_answer_response(monkeypatch):
    no_answer = "The provided context does not contain information relevant to this question."
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM(no_answer))
    result = generate("What is quantum physics?", IRRELEVANT_CHUNKS, max_vector_score=0.15)
    text_lower = result["response"].lower()
    assert any(word in text_lower for word in ["not", "cannot", "no information", "don't", "doesn't", "context does not"])


def test_high_relevance_score_allows_normal_generation(monkeypatch):
    answer = "Machine learning is a subset of AI that learns from data [1]."
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM(answer))
    result = generate("What is ML?", RELEVANT_CHUNKS, max_vector_score=0.82)
    assert "[1]" in result["response"]


def test_relevance_threshold_boundary(monkeypatch):
    """Score exactly at threshold (0.40) should pass through normally."""
    answer = "Answer [1]."
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: _FakeLLM(answer))
    result = generate("query", RELEVANT_CHUNKS, max_vector_score=0.40)
    assert result["response"] == answer


# ── Prompt contains context and query ──────────────────────────────────────────

def test_prompt_includes_all_chunk_texts(monkeypatch):
    fake = _CaptureLLM("Answer [1].")
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: fake)
    generate("What is ML?", RELEVANT_CHUNKS)
    for chunk in RELEVANT_CHUNKS:
        assert chunk["text"][:30] in fake.captured_prompt


def test_prompt_includes_query(monkeypatch):
    fake = _CaptureLLM("Answer.")
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: fake)
    generate("What is supervised learning?", RELEVANT_CHUNKS)
    assert "What is supervised learning?" in fake.captured_prompt


def test_irrelevant_prompt_includes_warning_instruction(monkeypatch):
    """When max_vector_score is low, the prompt must warn the model about poor context."""
    fake = _CaptureLLM("No relevant info.")
    monkeypatch.setattr(mod, "ChatGoogleGenerativeAI", lambda **kw: fake)
    generate("Quantum physics question", IRRELEVANT_CHUNKS, max_vector_score=0.10)
    prompt = fake.captured_prompt.lower()
    assert any(phrase in prompt for phrase in ["not relevant", "may not", "low confidence", "might not contain", "warning"])
