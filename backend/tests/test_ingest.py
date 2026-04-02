"""
Tests for pipeline/ingest.py

Run: cd backend && python -m pytest tests/test_ingest.py -v
"""
import pytest
from pipeline.ingest import _is_usable, _clean_markdown


# ── _is_usable ─────────────────────────────────────────────────────────────────

def test_usable_normal_text():
    assert _is_usable("This is a normal paragraph with actual content about machine learning.")

def test_usable_rejects_only_dashes():
    # What pymupdf4llm returns for image-only PDFs
    assert not _is_usable("-----\n\n-----\n\n-----\n\n-----")

def test_usable_rejects_whitespace_only():
    assert not _is_usable("   \n\n   \n\n   ")

def test_usable_rejects_short_text():
    assert not _is_usable("Hello")  # less than 50 real chars

def test_usable_accepts_mixed_with_enough_content():
    text = "-----\n\nRetrieval Augmented Generation (RAG) combines retrieval and generation for better answers.\n\n-----"
    assert _is_usable(text)


# ── _clean_markdown ────────────────────────────────────────────────────────────

def test_clean_removes_dash_only_lines():
    text = "Intro\n\n-----\n\nContent here\n\n---\n\nMore content"
    cleaned = _clean_markdown(text)
    assert "-----" not in cleaned
    assert "---" not in cleaned
    assert "Content here" in cleaned

def test_clean_preserves_real_content():
    text = "# Heading\n\nSome paragraph with real text.\n\n-----\n\nAnother paragraph."
    cleaned = _clean_markdown(text)
    assert "Heading" in cleaned
    assert "real text" in cleaned
    assert "Another paragraph" in cleaned

def test_clean_collapses_excessive_blank_lines():
    text = "Para one.\n\n\n\n\n\nPara two."
    cleaned = _clean_markdown(text)
    assert "\n\n\n" not in cleaned

def test_clean_does_not_remove_inline_dashes():
    """Dashes inside words or used as hyphens must not be stripped."""
    text = "state-of-the-art methods are well-known in the field of machine learning."
    cleaned = _clean_markdown(text)
    assert "state-of-the-art" in cleaned
    assert "well-known" in cleaned
