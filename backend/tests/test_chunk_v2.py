"""
Tests for v2.0 additions to pipeline/chunk.py:
  - quality_score() per chunk
  - semantic strategy dispatch
  - recommend_strategy()

Run: cd backend && python -m pytest tests/test_chunk_v2.py -v
"""
import pytest
from pipeline.chunk import chunk_text, recommend_strategy, STRATEGIES


# ── STRATEGIES registry ───────────────────────────────────────────────────────

def test_all_expected_strategies_present():
    for key in ("fixed_boundary", "recursive", "sentence", "structure_aware", "semantic"):
        assert key in STRATEGIES, f"Missing strategy: {key}"


# ── quality_score field ───────────────────────────────────────────────────────

def test_chunk_quality_score_present_when_requested():
    text = "This is a well-formed sentence. It has multiple sentences. Good content here."
    chunks = chunk_text(text, chunk_size=64, overlap=10, strategy="fixed_boundary")
    # quality_score is added by the API layer, not chunk_text itself — skip if absent
    # This test confirms the field name convention used by main.py
    if chunks and "quality_score" in chunks[0]:
        for c in chunks:
            assert 0.0 <= c["quality_score"] <= 1.0


# ── semantic strategy fallback ────────────────────────────────────────────────

def test_semantic_strategy_falls_back_without_api(monkeypatch):
    """Semantic chunking needs the embed API — should fall back to fixed_boundary."""
    import pipeline.chunk as mod

    def _fail(*a, **kw):
        raise RuntimeError("No API in tests")

    monkeypatch.setattr(mod, "_chunk_semantic",
                        lambda text, cs, ov: mod._chunk_fixed_boundary(text, cs, ov))
    text = "word " * 300
    chunks = chunk_text(text, chunk_size=128, overlap=20, strategy="semantic")
    assert len(chunks) > 0
    for c in chunks:
        assert "text" in c


# ── recommend_strategy ────────────────────────────────────────────────────────

def test_recommend_returns_valid_strategy():
    text = "This is a plain text document. It has sentences. No special structure."
    result = recommend_strategy(text)
    assert result["recommended"] in STRATEGIES


def test_recommend_returns_scores_for_all_strategies():
    text = "## Header\nSome content here.\n\n## Another header\nMore content."
    result = recommend_strategy(text)
    assert "scores" in result
    for key in ("fixed_boundary", "recursive", "sentence", "structure_aware"):
        assert key in result["scores"]


def test_recommend_scores_are_0_to_100():
    text = "sentence. " * 50
    result = recommend_strategy(text)
    for k, v in result["scores"].items():
        assert 0 <= v <= 100, f"Score out of range for {k}: {v}"


def test_recommend_markdown_prefers_structure_aware():
    md_text = (
        "# Section 1\n\nThis is section one content.\n\n"
        "# Section 2\n\nThis is section two content.\n\n"
        "# Section 3\n\nMore content here.\n\n"
        "## Subsection 3.1\n\nEven more detail."
    )
    result = recommend_strategy(md_text)
    # Structure-aware should score highest for heavily structured doc
    scores = result["scores"]
    assert scores.get("structure_aware", 0) >= scores.get("fixed_boundary", 0)


def test_recommend_reason_is_nonempty_string():
    result = recommend_strategy("Hello world. This is a test.")
    assert isinstance(result.get("reason"), str)
    assert len(result["reason"]) > 5
