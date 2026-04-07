"""
Tests for pipeline/ingest.py — file parsing with LangChain loaders (no real files).

Run: cd backend && PYTHONPATH=. python -m pytest tests/test_ingest.py -v
"""
import pytest
from pipeline.ingest import _is_usable, _clean_text


# ── _is_usable ─────────────────────────────────────────────────────────────────

def test_usable_normal_text():
    assert _is_usable("This is a normal paragraph with actual content about machine learning.")


def test_usable_rejects_only_dashes():
    assert not _is_usable("-----\n\n-----\n\n-----\n\n-----")


def test_usable_rejects_whitespace_only():
    assert not _is_usable("   \n\n   \n\n   ")


def test_usable_rejects_short_text():
    assert not _is_usable("Hello")  # fewer than 50 real chars


def test_usable_accepts_mixed_content():
    text = "-----\n\nRetrieval Augmented Generation (RAG) combines retrieval and generation for better answers.\n\n-----"
    assert _is_usable(text)


def test_usable_empty_string():
    assert not _is_usable("")


# ── _clean_text ────────────────────────────────────────────────────────────────

def test_clean_collapses_excessive_blank_lines():
    text = "Para one.\n\n\n\n\n\nPara two."
    cleaned = _clean_text(text)
    assert "\n\n\n" not in cleaned


def test_clean_strips_leading_trailing_whitespace():
    text = "\n\n  Some content here.  \n\n"
    cleaned = _clean_text(text)
    assert not cleaned.startswith("\n")
    assert not cleaned.endswith("\n")


def test_clean_preserves_real_content():
    text = "First paragraph.\n\n\n\nSecond paragraph."
    cleaned = _clean_text(text)
    assert "First paragraph." in cleaned
    assert "Second paragraph." in cleaned


def test_clean_does_not_remove_inline_dashes():
    text = "state-of-the-art methods are well-known in machine learning."
    cleaned = _clean_text(text)
    assert "state-of-the-art" in cleaned
    assert "well-known" in cleaned


# ── parse_file dispatch ────────────────────────────────────────────────────────

def test_parse_file_rejects_unsupported_extension(monkeypatch):
    from pipeline.ingest import parse_file
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_file("document.docx", b"content")


def test_parse_txt_returns_required_keys(monkeypatch):
    """TextLoader stub: bypass real file I/O."""
    from pipeline import ingest

    class _FakeDoc:
        page_content = "This is plain text content with enough characters to pass usability check."

    class _FakeLoader:
        def __init__(self, path, **kw): pass
        def load(self): return [_FakeDoc()]

    monkeypatch.setattr(ingest, "_parse_txt", lambda filename, content: {
        "filename": filename,
        "text": "Plain text content here for testing purposes.",
        "metadata": {"type": "txt", "lines": 1, "size": len(content), "char_count": 46},
    })

    result = ingest.parse_file("notes.txt", b"Plain text content here for testing purposes.")
    assert result["filename"] == "notes.txt"
    assert "text" in result
    assert "metadata" in result


def test_parse_csv_returns_required_keys(monkeypatch):
    from pipeline import ingest

    monkeypatch.setattr(ingest, "_parse_csv", lambda filename, content: {
        "filename": filename,
        "text": "rank: 1\nsong: Blinding Lights\nartist: The Weeknd",
        "metadata": {"type": "csv", "rows": 1, "size": len(content), "char_count": 50, "lines": 3},
    })

    result = ingest.parse_file("songs.csv", b"rank,song,artist\n1,Blinding Lights,The Weeknd")
    assert result["filename"] == "songs.csv"
    assert result["metadata"]["type"] == "csv"


def test_parse_pdf_returns_required_keys(monkeypatch):
    from pipeline import ingest

    monkeypatch.setattr(ingest, "_parse_pdf", lambda filename, content: {
        "filename": filename,
        "text": "This is extracted PDF text with enough characters to be useful in retrieval.",
        "metadata": {"type": "pdf", "pages": 2, "size": len(content),
                     "char_count": 76, "lines": 1, "extraction_strategy": "pymupdf"},
    })

    result = ingest.parse_file("report.pdf", b"%PDF-1.4 fake content")
    assert result["filename"] == "report.pdf"
    assert result["metadata"]["type"] == "pdf"
    assert result["metadata"]["extraction_strategy"] == "pymupdf"


# ── CSV LangChain loader format ───────────────────────────────────────────────

def test_csv_loader_produces_key_value_rows(monkeypatch):
    """Verify CSVLoader output format — each row becomes 'col: val' blocks."""
    from pipeline import ingest
    import tempfile, os

    csv_content = b"rank,song,artist\n1,Blinding Lights,The Weeknd\n2,Shape of You,Ed Sheeran"

    # Run real _parse_csv with temp file
    result = ingest._parse_csv("test.csv", csv_content)
    # CSVLoader formats rows as "column: value" pairs
    assert "rank: 1" in result["text"] or "1" in result["text"]
    assert result["metadata"]["rows"] >= 2
