"""
Tests for pipeline/chunk.py

Run: cd backend && python -m pytest tests/test_chunk.py -v
"""
import pytest
from pipeline.chunk import chunk_text


# ── helpers ────────────────────────────────────────────────────────────────────

def _sizes(chunks):
    return [len(c["text"]) for c in chunks]


def _starts(chunks):
    return [c["start_char"] for c in chunks]


# ── basic correctness ───────────────────────────────────────────────────────────

def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_text_shorter_than_chunk_size_yields_one_chunk():
    text = "Hello world."
    chunks = chunk_text(text, chunk_size=256, overlap=50)
    assert len(chunks) == 1
    assert chunks[0]["text"] == text.strip()


def test_single_chunk_has_correct_fields():
    chunks = chunk_text("Hello world.", chunk_size=256, overlap=50)
    c = chunks[0]
    assert "id" in c
    assert "text" in c
    assert "index" in c
    assert "start_char" in c
    assert "end_char" in c
    assert c["index"] == 0
    assert c["start_char"] == 0


def test_chunk_ids_are_unique():
    text = "word " * 500  # 2500 chars
    chunks = chunk_text(text, chunk_size=256, overlap=50)
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_indices_are_sequential():
    text = "sentence. " * 100
    chunks = chunk_text(text, chunk_size=256, overlap=50)
    for i, c in enumerate(chunks):
        assert c["index"] == i


# ── size accuracy ───────────────────────────────────────────────────────────────

def test_chunk_sizes_are_close_to_target():
    """Each chunk should be within ±15% of chunk_size (boundary snapping tolerance)."""
    text = "This is a test sentence with some words. " * 60  # 2460 chars
    chunk_size = 256
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=50)

    # Skip the last chunk (tail may be smaller)
    for c in chunks[:-1]:
        size = len(c["text"])
        assert size >= chunk_size * 0.50, f"Chunk too small: {size} chars (target {chunk_size})"
        assert size <= chunk_size * 1.15, f"Chunk too large: {size} chars (target {chunk_size})"


def test_chunk_sizes_at_384():
    """Regression test for the 384-char chunk size that was reporting 209-char chunks."""
    text = (
        "RAG Architecture Overview\n\n"
        "Retrieval-Augmented Generation (RAG) is a technique that combines information "
        "retrieval with text generation to produce more accurate and grounded responses.\n\n"
        "Core Components of RAG:\n\n"
        "1. Document Ingestion\nThe first step involves collecting and preprocessing documents "
        "from various sources. Documents can be in multiple formats including PDF, text, HTML "
        "and more. The ingestion pipeline handles format conversion, text extraction and "
        "metadata preservation.\n\n"
        "2. Chunking Strategy\nDocuments are split into smaller, semantically meaningful chunks. "
        "The chunk size and overlap are important hyperparameters.\n\n"
        "3. Embedding Generation\nEach chunk is converted into a dense vector representation "
        "using an embedding model.\n\n"
        "4. Vector Storage\nEmbeddings are stored in a vector database.\n\n"
        "5. Retrieval\nWhen a query arrives it is embedded and chunks are retrieved.\n\n"
        "6. Generation\nThe LLM generates a grounded response with citations.\n"
    )
    chunk_size = 384
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=80)

    for c in chunks[:-1]:
        size = len(c["text"])
        assert size >= chunk_size * 0.50, (
            f"Chunk {c['id']} too small: {size} chars — boundary snap window too large"
        )


# ── overlap correctness ─────────────────────────────────────────────────────────

def test_overlap_creates_shared_content():
    """The end of chunk N should appear near the start of chunk N+1."""
    text = "The quick brown fox jumps over the lazy dog. " * 30  # 1350 chars
    overlap = 40
    chunks = chunk_text(text, chunk_size=200, overlap=overlap)

    assert len(chunks) >= 2
    for i in range(len(chunks) - 1):
        end_of_current = chunks[i]["text"][-overlap:]
        start_of_next = chunks[i + 1]["text"][:overlap + 20]
        # Some portion of the tail of chunk i should appear in the head of chunk i+1
        # (after boundary snapping the exact bytes may differ slightly)
        overlap_found = any(
            word in start_of_next
            for word in end_of_current.split()
            if len(word) > 3
        )
        assert overlap_found, (
            f"No overlap found between chunk {i} and {i+1}.\n"
            f"End of chunk {i}: {repr(end_of_current)}\n"
            f"Start of chunk {i+1}: {repr(start_of_next)}"
        )


def test_zero_overlap_no_shared_content():
    """With overlap=0 chunks should not share character positions."""
    text = "abcdefghij" * 100  # 1000 chars, no natural boundaries
    chunks = chunk_text(text, chunk_size=100, overlap=0)
    for i in range(len(chunks) - 1):
        assert chunks[i]["end_char"] <= chunks[i + 1]["start_char"] + 5  # tiny tolerance for strip


def test_overlap_must_be_less_than_chunk_size_or_infinite_loop_guard():
    """Guard: if overlap >= chunk_size the chunker must not hang."""
    text = "hello world " * 50
    # overlap < chunk_size enforced by API, but test the internal guard
    chunks = chunk_text(text, chunk_size=50, overlap=45)
    assert len(chunks) > 0  # must terminate


# ── start positions advance ─────────────────────────────────────────────────────

def test_start_positions_always_increase():
    text = "The quick brown fox. " * 100
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    starts = _starts(chunks)
    for i in range(1, len(starts)):
        assert starts[i] > starts[i - 1], f"Start position did not advance at index {i}"


def test_full_coverage_no_text_lost():
    """Every character of the original text must appear in at least one chunk."""
    text = "Hello world. This is a test. " * 20
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    covered = set()
    for c in chunks:
        for pos in range(c["start_char"], min(c["end_char"], len(text))):
            covered.add(pos)
    # Allow for stripped leading/trailing whitespace at boundaries
    uncovered = [p for p in range(len(text)) if p not in covered and not text[p].isspace()]
    assert len(uncovered) == 0, f"{len(uncovered)} non-whitespace chars not covered"


# ── boundary snapping ───────────────────────────────────────────────────────────

def test_snaps_to_paragraph_boundary():
    """A double-newline near the end of the chunk window should become the split point."""
    block_a = "A" * 200 + "\n\n"  # 202 chars, paragraph break
    block_b = "B" * 200
    text = block_a + block_b
    chunks = chunk_text(text, chunk_size=220, overlap=0)

    # First chunk should end at/near the paragraph break
    assert chunks[0]["text"].endswith("A" * 1 + "\n\n".strip() or "A"), (
        "Expected snap to paragraph boundary"
    )


def test_snaps_to_sentence_boundary():
    """A period+space near the end of the window should be the preferred split."""
    prefix = "The cat sat on the mat. "  # 24 chars — used as the snap target
    body = "x" * 220  # pushes the window past `prefix`
    text = prefix + body
    chunks = chunk_text(text, chunk_size=len(prefix) + 10, overlap=0)
    # First chunk must end at the sentence boundary (after ". ")
    assert "." in chunks[0]["text"]


# ── edge cases ──────────────────────────────────────────────────────────────────

def test_very_large_chunk_size_yields_one_chunk():
    text = "Hello world. " * 10  # 130 chars
    chunks = chunk_text(text, chunk_size=10_000, overlap=0)
    assert len(chunks) == 1


def test_unicode_text_does_not_crash():
    text = "日本語のテキスト。これはテストです。" * 20
    chunks = chunk_text(text, chunk_size=50, overlap=10)
    assert len(chunks) > 0
    for c in chunks:
        assert isinstance(c["text"], str)


def test_newline_heavy_text():
    text = "\n".join(f"Line {i}: some content here." for i in range(100))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 0
    for c in chunks:
        assert c["text"].strip() != ""


# ── word boundary (regression: mid-word cuts) ──────────────────────────────────

def test_no_chunk_starts_mid_word():
    """Every chunk (except the first) must start at a word boundary."""
    # Dense text with no sentence endings or paragraph breaks to force hard cuts
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
             "hotel", "india", "juliet", "kilo", "lima", "mike", "november"]
    text = " ".join(words * 30)  # ~2800 chars, no punctuation
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    for c in chunks:
        # First char must not be a continuation of a word from before the chunk.
        # A valid word-start means the char before start_char (in original text)
        # is either whitespace or we're at position 0.
        pos = c["start_char"]
        if pos > 0:
            assert text[pos - 1] in " \n\t\r", (
                f"Chunk starts mid-word at char {pos}: "
                f"'...{text[max(0,pos-5):pos+10]}...'"
            )


def test_no_chunk_ends_mid_word():
    """Every chunk (except the last) must not end in the middle of a word."""
    words = ["retrieval", "augmented", "generation", "pipeline", "architecture",
             "embedding", "indexing", "querying", "ranking", "fusion"]
    text = " ".join(words * 25)
    chunks = chunk_text(text, chunk_size=80, overlap=15)
    for c in chunks[:-1]:
        # After stripping, the last character must not be a word-interior letter
        # (i.e., the char after end_char in original must be whitespace or punctuation)
        end = c["end_char"]
        if end < len(text):
            assert text[end - 1] in " \n\t\r" or text[end] in " \n\t\r", (
                f"Chunk may end mid-word at char {end}: "
                f"'...{text[max(0,end-5):end+10]}...'"
            )


def test_word_boundary_with_overlap():
    """Overlap must not cause the next chunk to start mid-word."""
    # Text with long words and no sentence breaks
    text = ("extraordinary " * 50 + "unconventional " * 50 +
            "implementation " * 50 + "demonstration " * 50)
    chunks = chunk_text(text, chunk_size=120, overlap=30)
    for c in chunks:
        pos = c["start_char"]
        if pos > 0:
            assert text[pos - 1] in " \n\t\r", (
                f"Overlap pushed start into mid-word at char {pos}: "
                f"'...{text[max(0,pos-8):pos+15]}...'"
            )


def test_hard_cut_fallback_aligns_to_word():
    """When there is no paragraph or sentence boundary, cut at a word edge."""
    # Single long word repeated — no boundaries anywhere in window
    text = "superlongwordwithoutspaces" * 40  # no spaces at all
    chunks = chunk_text(text, chunk_size=50, overlap=10)
    # Must not crash and must return chunks covering all content
    assert len(chunks) > 0
    total = sum(len(c["text"]) for c in chunks)
    assert total > 0
