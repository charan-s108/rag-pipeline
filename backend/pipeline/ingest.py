import io
import csv
import os
import re
import tempfile
from pathlib import Path


def parse_file(filename: str, content: bytes) -> dict:
    """Parse an uploaded file (PDF/TXT/CSV) and return extracted text + metadata."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(filename, content)
    elif ext == ".txt":
        return _parse_txt(filename, content)
    elif ext == ".csv":
        return _parse_csv(filename, content)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Allowed: .pdf .txt .csv")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _is_usable(text: str) -> bool:
    """Return True if text has enough real content (not just separators/whitespace)."""
    # Strip markdown horizontal rules and whitespace, check what's left
    cleaned = re.sub(r"-{3,}", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return len(cleaned) >= 50


def _clean_markdown(text: str) -> str:
    """Remove noisy pymupdf4llm artefacts: lone dashes, excessive blank lines."""
    # Remove lines that are only dashes (table separators / hrules)
    lines = text.splitlines()
    lines = [l for l in lines if not re.fullmatch(r"\s*-{2,}\s*", l)]
    text = "\n".join(lines)
    # Collapse 3+ blank lines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── PDF parsing (3-strategy fallback chain) ────────────────────────────────────

def _parse_pdf(filename: str, content: bytes) -> dict:
    import fitz  # PyMuPDF

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        doc = fitz.open(tmp_path)
        page_count = doc.page_count

        # Strategy 1: pymupdf4llm markdown (best for structured PDFs)
        text, strategy = _try_pymupdf4llm(tmp_path)

        # Strategy 2: PyMuPDF plain text extraction (fallback for text PDFs)
        if not _is_usable(text):
            text, strategy = _try_fitz_plain(doc)

        # Strategy 3: OCR via pytesseract (fallback for scanned/image PDFs)
        if not _is_usable(text):
            text, strategy = _try_ocr(doc, tmp_path)

        doc.close()

        if not _is_usable(text):
            raise ValueError(
                "Could not extract readable text from this PDF. "
                "It may be a scanned image without an embedded text layer and OCR is unavailable. "
                "Try converting it to a text-searchable PDF first, or export as .txt."
            )

        text = _clean_markdown(text)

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


def _try_pymupdf4llm(tmp_path: str) -> tuple[str, str]:
    try:
        import pymupdf4llm
        text = pymupdf4llm.to_markdown(tmp_path)
        return text, "pymupdf4llm"
    except Exception:
        return "", "pymupdf4llm_failed"


def _try_fitz_plain(doc) -> tuple[str, str]:
    """Extract raw text from every page with PyMuPDF."""
    try:
        pages = []
        for page in doc:
            pages.append(page.get_text("text"))
        text = "\n\n".join(p for p in pages if p.strip())
        return text, "fitz_plain"
    except Exception:
        return "", "fitz_plain_failed"


def _try_ocr(doc, tmp_path: str) -> tuple[str, str]:
    """Render each page to an image and run pytesseract OCR."""
    try:
        import pytesseract
        from PIL import Image

        pages = []
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            pages.append(pytesseract.image_to_string(img))

        text = "\n\n".join(p for p in pages if p.strip())
        return text, "ocr_tesseract"
    except ImportError:
        return "", "ocr_unavailable"
    except Exception:
        return "", "ocr_failed"


# ── TXT / CSV ──────────────────────────────────────────────────────────────────

def _parse_txt(filename: str, content: bytes) -> dict:
    text = content.decode("utf-8", errors="replace")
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


def _parse_csv(filename: str, content: bytes) -> dict:
    text_io = io.StringIO(content.decode("utf-8", errors="replace"))
    reader = csv.reader(text_io)
    rows = list(reader)
    lines = [", ".join(row) for row in rows]
    text = "\n".join(lines)
    return {
        "filename": filename,
        "text": text,
        "metadata": {
            "type": "csv",
            "rows": len(rows),
            "columns": len(rows[0]) if rows else 0,
            "size": len(content),
            "char_count": len(text),
            "lines": len(lines),
        },
    }
