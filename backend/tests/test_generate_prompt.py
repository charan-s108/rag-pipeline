"""
Tests for generate.py prompt logic (no API calls — patches the client).

Run: cd backend && python -m pytest tests/test_generate_prompt.py -v
"""
import pytest
from unittest.mock import patch, MagicMock
from pipeline.generate import generate


def _make_mock_response(text: str, prompt_tokens: int = 100, candidate_tokens: int = 50):
    mock_resp = MagicMock()
    mock_resp.text = text
    mock_resp.usage_metadata.prompt_token_count = prompt_tokens
    mock_resp.usage_metadata.candidates_token_count = candidate_tokens
    return mock_resp


def _mock_client(response_text: str):
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _make_mock_response(response_text)
    return mock_client


RELEVANT_CHUNKS = [
    {"text": "Machine learning is a subset of artificial intelligence that enables systems to learn from data."},
    {"text": "Supervised learning uses labeled training data to map inputs to outputs."},
    {"text": "Neural networks consist of layers of interconnected nodes that process information."},
]

IRRELEVANT_CHUNKS = [
    {"text": "The Eiffel Tower is located in Paris, France, built in 1889."},
    {"text": "Photosynthesis is the process by which plants convert sunlight into glucose."},
]


# ── Response structure ──────────────────────────────────────────────────────────

def test_generate_returns_required_fields():
    with patch("pipeline.generate._client", return_value=_mock_client("Answer [1].")):
        result = generate("What is ML?", RELEVANT_CHUNKS)
    assert "response" in result
    assert "citations" in result
    assert "tokens_in" in result
    assert "tokens_out" in result
    assert "model" in result
    assert "confidence" in result


def test_citations_are_extracted_correctly():
    with patch("pipeline.generate._client", return_value=_mock_client("ML is AI [1]. It uses data [2][3].")):
        result = generate("What is ML?", RELEVANT_CHUNKS)
    assert result["citations"] == [1, 2, 3]


def test_citations_out_of_range_are_ignored():
    """Citation [99] should not appear when there are only 3 chunks."""
    with patch("pipeline.generate._client", return_value=_mock_client("Answer [1][99].")):
        result = generate("query", RELEVANT_CHUNKS)
    assert 99 not in result["citations"]
    assert 1 in result["citations"]


def test_no_citations_in_response():
    with patch("pipeline.generate._client", return_value=_mock_client("I don't know.")):
        result = generate("query", RELEVANT_CHUNKS)
    assert result["citations"] == []


def test_confidence_scales_with_citation_count():
    with patch("pipeline.generate._client", return_value=_mock_client("[1][2][3]")):
        r3 = generate("q", RELEVANT_CHUNKS)
    with patch("pipeline.generate._client", return_value=_mock_client("[1]")):
        r1 = generate("q", RELEVANT_CHUNKS)
    assert r3["confidence"] >= r1["confidence"]


def test_confidence_never_exceeds_0_97():
    with patch("pipeline.generate._client", return_value=_mock_client("[1][2][3][4][5][6][7][8][9][10]")):
        result = generate("q", RELEVANT_CHUNKS * 10)
    assert result["confidence"] <= 0.97


def test_token_counts_are_non_negative():
    with patch("pipeline.generate._client", return_value=_mock_client("Answer.")):
        result = generate("q", RELEVANT_CHUNKS)
    assert result["tokens_in"] >= 0
    assert result["tokens_out"] >= 0


# ── Irrelevant context detection ───────────────────────────────────────────────

def test_low_relevance_score_triggers_no_answer_response():
    """
    When max_vector_score is below the threshold, generate() must produce
    a response that acknowledges the context is not relevant — not a hallucinated answer.
    """
    no_answer = "The provided context does not contain information relevant to this question."
    with patch("pipeline.generate._client", return_value=_mock_client(no_answer)):
        result = generate("What is quantum physics?", IRRELEVANT_CHUNKS, max_vector_score=0.15)
    # The response should contain some form of "not" / "cannot" / "no information"
    text_lower = result["response"].lower()
    assert any(word in text_lower for word in ["not", "cannot", "no information", "don't", "doesn't", "context does not"]), (
        f"Expected a refusal response for irrelevant context, got: {result['response']}"
    )


def test_high_relevance_score_allows_normal_generation():
    answer = "Machine learning is a subset of AI that learns from data [1]."
    with patch("pipeline.generate._client", return_value=_mock_client(answer)):
        result = generate("What is ML?", RELEVANT_CHUNKS, max_vector_score=0.82)
    assert "[1]" in result["response"]


def test_relevance_threshold_boundary():
    """Score exactly at threshold (0.40) should pass through normally."""
    answer = "Answer [1]."
    with patch("pipeline.generate._client", return_value=_mock_client(answer)):
        result = generate("query", RELEVANT_CHUNKS, max_vector_score=0.40)
    assert result["response"] == answer


# ── Prompt contains context and query ──────────────────────────────────────────

def test_prompt_includes_all_chunk_texts():
    captured_prompt = {}

    def capture_generate(model, contents):
        captured_prompt["prompt"] = contents
        return _make_mock_response("Answer [1].")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = capture_generate

    with patch("pipeline.generate._client", return_value=mock_client):
        generate("What is ML?", RELEVANT_CHUNKS)

    prompt = captured_prompt["prompt"]
    for chunk in RELEVANT_CHUNKS:
        assert chunk["text"][:30] in prompt, f"Chunk text missing from prompt: {chunk['text'][:30]}"


def test_prompt_includes_query():
    captured_prompt = {}

    def capture_generate(model, contents):
        captured_prompt["prompt"] = contents
        return _make_mock_response("Answer.")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = capture_generate

    with patch("pipeline.generate._client", return_value=mock_client):
        generate("What is supervised learning?", RELEVANT_CHUNKS)

    assert "What is supervised learning?" in captured_prompt["prompt"]


def test_irrelevant_prompt_includes_warning_instruction():
    """When max_vector_score is low, the prompt must warn the model about poor context."""
    captured_prompt = {}

    def capture_generate(model, contents):
        captured_prompt["prompt"] = contents
        return _make_mock_response("No relevant info.")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = capture_generate

    with patch("pipeline.generate._client", return_value=mock_client):
        generate("Quantum physics question", IRRELEVANT_CHUNKS, max_vector_score=0.10)

    prompt = captured_prompt["prompt"].lower()
    assert any(phrase in prompt for phrase in ["not relevant", "may not", "low confidence", "might not contain"]), (
        "Expected low-relevance warning in prompt when max_vector_score is low"
    )
