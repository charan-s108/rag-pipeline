"""
File ingestion using LangChain document loaders as the primary parsing layer.

PDF strategy:
  1. LangChain PyMuPDFLoader  — fast, structured, markdown-aware
  2. pytesseract OCR fallback — for scanned / image-only PDFs

CSV strategy: LangChain CSVLoader — each row becomes a key: value text block.
TXT strategy: LangChain TextLoader — UTF-8 with error replacement fallback.
"""

import os
import re
import tempfile
from pathlib import Path


def parse_file(filename: str, content: bytes) -> dict:
    """Parse an uploaded file (PDF / TXT / CSV) and return extracted text + metadata."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(filename, content)
    elif ext == ".txt":
        return _parse_txt(filename, content)
    elif ext == ".csv":
        return _parse_csv(filename, content)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Allowed: .pdf .txt .csv")


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _is_usable(text: str) -> bool:
    """Return True when the extracted text has enough real content."""
    cleaned = re.sub(r"-{3,}", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return len(cleaned) >= 50


def _clean_text(text: str) -> str:
    """Collapse excessive blank lines and strip leading/trailing whitespace."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── PDF ────────────────────────────────────────────────────────────────────────

def _parse_pdf(filename: str, content: bytes) -> dict:
    from langchain_community.document_loaders import PyMuPDFLoader

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        # Strategy 1: LangChain PyMuPDFLoader
        text, page_count, strategy = "", 0, "pymupdf"
        try:
            loader = PyMuPDFLoader(tmp_path)
            docs = loader.load()
            page_count = len(docs)
            text = "\n\n".join(d.page_content for d in docs if d.page_content.strip())
        except Exception:
            strategy = "pymupdf_failed"

        # Strategy 2: pytesseract OCR (scanned / image PDFs)
        if not _is_usable(text):
            text, strategy = _try_ocr(tmp_path)

        if not _is_usable(text):
            raise ValueError(
                "Could not extract readable text from this PDF. "
                "It may be a scanned image without an embedded text layer and OCR is unavailable. "
                "Try converting it to a text-searchable PDF first, or export as .txt."
            )

        text = _clean_text(text)

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return {
        "filename": filename,
        "text": text,
        "metadata": {
            "type": "pdf",
            "pages": page_count,
            "size": len(content),
            "char_count": len(text),
            "lines": text.count("\n"),
            "extraction_strategy": strategy,
        },
    }


def _try_ocr(tmp_path: str) -> tuple[str, str]:
    """Render each PDF page to an image and run pytesseract OCR."""
    try:
        import fitz
        import pytesseract
        from PIL import Image

        doc = fitz.open(tmp_path)
        pages = []
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            pages.append(pytesseract.image_to_string(img))
        doc.close()

        text = "\n\n".join(p for p in pages if p.strip())
        return text, "ocr_tesseract"
    except ImportError:
        return "", "ocr_unavailable"
    except Exception:
        return "", "ocr_failed"


# ── TXT ────────────────────────────────────────────────────────────────────────

def _parse_txt(filename: str, content: bytes) -> dict:
    from langchain_community.document_loaders import TextLoader

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="wb") as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            loader = TextLoader(tmp_path, encoding="utf-8")
            docs = loader.load()
            text = "\n".join(d.page_content for d in docs)
        except Exception:
            # Fallback: decode bytes directly
            text = content.decode("utf-8", errors="replace")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    lines = text.splitlines()
    return {
        "filename": filename,
        "text": text,
        "metadata": {
            "type": "txt",
            "lines": len(lines),
            "size": len(content),
            "char_count": len(text),
        },
    }


# ── CSV ────────────────────────────────────────────────────────────────────────

def _parse_csv(filename: str, content: bytes) -> dict:
    from langchain_community.document_loaders import CSVLoader

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="wb") as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            # CSVLoader formats each row as "column: value\ncolumn: value"
            # which gives the LLM richer context than raw comma-separated values.
            loader = CSVLoader(tmp_path, encoding="utf-8")
            docs = loader.load()
            text = "\n\n".join(d.page_content for d in docs)
            row_count = len(docs)
        except Exception:
            # Fallback: manual CSV parsing
            import io, csv
            text_io = io.StringIO(content.decode("utf-8", errors="replace"))
            rows = [", ".join(row) for row in csv.reader(text_io)]
            text = "\n".join(rows)
            row_count = len(rows)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return {
        "filename": filename,
        "text": text,
        "metadata": {
            "type": "csv",
            "rows": row_count,
            "size": len(content),
            "char_count": len(text),
            "lines": len(text.splitlines()),
        },
    }
