import re
import uuid
from typing import List, Dict, Any


# ── Public API ─────────────────────────────────────────────────────────────────

STRATEGIES = {
    "fixed_boundary": "Fixed Size + Boundary Snap",
    "recursive":      "Recursive Splitting",
    "sentence":       "Sentence-Level",
    "structure_aware":"Structure-Aware",
    "semantic":       "Semantic (Embedding-Guided)",
}


def chunk_text(
    text: str,
    chunk_size: int = 256,
    overlap: int = 50,
    strategy: str = "fixed_boundary",
) -> List[dict]:
    """Dispatch to the requested chunking strategy."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []
    if strategy == "recursive":
        return _chunk_recursive(text, chunk_size, overlap)
    if strategy == "sentence":
        return _chunk_sentences(text, chunk_size, overlap)
    if strategy == "structure_aware":
        return _chunk_structure_aware(text, chunk_size, overlap)
    if strategy == "semantic":
        return _chunk_semantic(text, chunk_size, overlap)
    return _chunk_fixed_boundary(text, chunk_size, overlap)


def recommend_strategy(text: str) -> Dict[str, Any]:
    """
    Analyse the document and score each strategy.
    Returns the recommended strategy name, a human-readable reason,
    and a scores dict {strategy: 0-100}.
    """
    total_chars = max(len(text), 1)
    lines = text.splitlines()

    # ── Feature extraction ──────────────────────────────────────
    # Markdown / numbered headers
    md_headers     = sum(1 for l in lines if re.match(r"^#{1,4}\s", l))
    num_sections   = sum(1 for l in lines if re.match(r"^\d{1,2}\.\s+\S", l))
    header_density = (md_headers + num_sections) / (total_chars / 500)  # per 500 chars

    # Paragraph breaks
    para_breaks     = len(re.findall(r"\n\n", text))
    para_density    = para_breaks / (total_chars / 500)

    # Sentences
    raw_sentences   = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    sentence_count  = len(raw_sentences)
    avg_sent_len    = sum(len(s) for s in raw_sentences) / max(sentence_count, 1)
    sent_density    = sentence_count / (total_chars / 500)   # sentences per 500 chars

    # ── Score each strategy (0–100) ─────────────────────────────
    scores: Dict[str, int] = {}

    # Structure-aware: wins when there are clear sections/headers
    scores["structure_aware"] = min(100, int(
        header_density * 35 +
        (num_sections > 0) * 20 +
        (md_headers > 0) * 20 +
        para_density * 5
    ))

    # Sentence-level: wins when prose is well-formed and sentences are moderate length
    sentence_quality = max(0, 1 - abs(avg_sent_len - 80) / 120)   # peaks at ~80 chars
    scores["sentence"] = min(100, int(
        sentence_quality * 40 +
        sent_density * 15 +
        (avg_sent_len < 150) * 20 +
        (header_density < 1) * 15
    ))

    # Recursive: wins for mixed or loosely structured content with paragraph breaks
    scores["recursive"] = min(100, int(
        para_density * 25 +
        (header_density < 2) * 20 +
        (para_density > 1) * 20 +
        (sentence_count > 5) * 15
    ))

    # Fixed+boundary: solid default — penalised when structure is clearly present
    scores["fixed_boundary"] = min(100, int(
        50 +
        (header_density < 0.5) * 15 +
        (para_density < 1) * 15 -
        min(30, header_density * 10)
    ))

    best = max(scores, key=lambda k: scores[k])

    # ── Reason string ────────────────────────────────────────────
    reasons = {
        "structure_aware": (
            f"Detected {md_headers} markdown headers and {num_sections} numbered "
            f"sections — structure-aware chunking keeps each section intact."
        ),
        "sentence": (
            f"Well-formed prose with {sentence_count} sentences averaging "
            f"{avg_sent_len:.0f} chars — sentence-level chunking preserves meaning units."
        ),
        "recursive": (
            f"Mixed content with {para_breaks} paragraph breaks — recursive splitting "
            f"respects the natural hierarchy of the document."
        ),
        "fixed_boundary": (
            "Unstructured or densely packed text — fixed-size with boundary snapping "
            "gives consistent coverage without over-splitting."
        ),
    }

    return {
        "recommended": best,
        "reason": reasons[best],
        "scores": scores,
        "features": {
            "md_headers": md_headers,
            "numbered_sections": num_sections,
            "paragraph_breaks": para_breaks,
            "sentence_count": sentence_count,
            "avg_sentence_len": round(avg_sent_len, 1),
        },
    }


# ── Strategy 1: Fixed Size + Boundary Snap (original) ─────────────────────────

def _chunk_fixed_boundary(text: str, chunk_size: int, overlap: int) -> List[dict]:
    chunks = []
    start = 0
    idx = 0

    while start < len(text):
        end = start + chunk_size

        if end < len(text):
            snap = _find_boundary(text, end, max(30, chunk_size // 7))
            if snap and snap > start:
                end = snap
            else:
                pos = end
                while pos > start + 1 and text[pos - 1] not in " \n\t\r":
                    pos -= 1
                if pos > start + 1:
                    end = pos

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(_make(chunk, idx, start, min(end, len(text))))
            idx += 1

        next_start = end - overlap
        if 0 < next_start < len(text) and text[next_start - 1] not in " \n\t\r":
            while next_start < len(text) and text[next_start] not in " \n\t\r":
                next_start += 1
            if next_start < len(text):
                next_start += 1

        if next_start <= start:
            next_start = start + 1
        start = next_start
        if start >= len(text):
            break

    return chunks


# ── Strategy 2: Recursive Splitting ───────────────────────────────────────────

def _chunk_recursive(text: str, chunk_size: int, overlap: int) -> List[dict]:
    """
    Try separators in priority order: \\n\\n → \\n → . /!/? → space.
    Recursively split segments that are still too large.
    """
    SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", " "]

    def _split(segment: str, separators: list) -> List[str]:
        if len(segment) <= chunk_size or not separators:
            return [segment]
        sep = separators[0]
        parts = segment.split(sep)
        result, buf = [], ""
        for part in parts:
            candidate = (buf + sep + part).strip() if buf else part
            if len(candidate) <= chunk_size:
                buf = candidate
            else:
                if buf:
                    result.append(buf)
                # recurse on oversized part with remaining separators
                if len(part) > chunk_size:
                    result.extend(_split(part, separators[1:]))
                    buf = ""
                else:
                    buf = part
        if buf:
            result.append(buf)
        return result

    raw = _split(text, SEPARATORS)
    # Build chunks with overlap by sliding a window over the segments
    return _segments_to_chunks(raw, chunk_size, overlap)


# ── Strategy 3: Sentence-Level ─────────────────────────────────────────────────

def _chunk_sentences(text: str, chunk_size: int, overlap: int) -> List[dict]:
    """
    Split into sentences, accumulate until chunk_size, then slide with overlap.
    """
    # Simple but robust sentence splitter
    sentence_re = re.compile(r"(?<=[.!?])\s+(?=[A-Z\-\d\"\'])")
    sentences = [s.strip() for s in sentence_re.split(text) if s.strip()]
    if not sentences:
        return _chunk_fixed_boundary(text, chunk_size, overlap)

    return _segments_to_chunks(sentences, chunk_size, overlap)


# ── Strategy 4: Structure-Aware ────────────────────────────────────────────────

def _chunk_structure_aware(text: str, chunk_size: int, overlap: int) -> List[dict]:
    """
    Split on markdown headers (## / ###) and numbered sections (01. / 1. ).
    Each section is kept together; oversized sections fall back to fixed-boundary.
    """
    SECTION_RE = re.compile(
        r"(?=^(?:#{1,4}\s|\d{1,2}\.\s))",
        re.MULTILINE,
    )
    sections = [s.strip() for s in SECTION_RE.split(text) if s.strip()]

    if len(sections) <= 1:
        # No clear structure — fall back to recursive
        return _chunk_recursive(text, chunk_size, overlap)

    chunks = []
    idx = 0
    for section in sections:
        if len(section) <= chunk_size:
            if section:
                chunks.append(_make(section, idx, 0, len(section)))
                idx += 1
        else:
            # Section is too big — apply fixed-boundary within it
            sub = _chunk_fixed_boundary(section, chunk_size, overlap)
            for c in sub:
                c["id"] = f"chunk_{idx:03d}_{uuid.uuid4().hex[:6]}"
                c["index"] = idx
                idx += 1
            chunks.extend(sub)

    # Re-number and fix start/end_char relative to full text
    pos = 0
    for c in chunks:
        found = text.find(c["text"], pos)
        if found != -1:
            c["start_char"] = found
            c["end_char"] = found + len(c["text"])
            pos = found

    return chunks


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _make(text: str, idx: int, start: int, end: int) -> dict:
    return {
        "id": f"chunk_{idx:03d}_{uuid.uuid4().hex[:6]}",
        "text": text,
        "index": idx,
        "start_char": start,
        "end_char": end,
    }


def _segments_to_chunks(segments: List[str], chunk_size: int, overlap: int) -> List[dict]:
    """
    Given a list of text segments (sentences, paragraphs, etc.) pack them into
    chunks of up to chunk_size chars, then slide back by overlap chars.
    """
    chunks = []
    idx = 0
    i = 0

    while i < len(segments):
        buf = segments[i]
        j = i + 1
        while j < len(segments) and len(buf) + 1 + len(segments[j]) <= chunk_size:
            buf = buf + " " + segments[j]
            j += 1
        # j is the exclusive end index; segments i..j-1 are in this chunk.

        if buf.strip():
            chunks.append(_make(buf.strip(), idx, 0, len(buf.strip())))
            idx += 1

        # Walk back from j-1 to find the overlap start, but MUST advance
        # past i to prevent an infinite loop when j == i+1.
        if overlap > 0 and j < len(segments):
            carried = 0
            next_i = j - 1
            while next_i > i and carried < overlap:
                carried += len(segments[next_i]) + 1
                next_i -= 1
            i = max(next_i, i + 1)  # guarantee forward progress
        else:
            i = j

    # Fix start/end_char by reconstructing positions in the joined text
    joined = " ".join(segments)
    pos = 0
    for c in chunks:
        found = joined.find(c["text"], pos)
        if found != -1:
            c["start_char"] = found
            c["end_char"] = found + len(c["text"])
            pos = found

    return chunks


def quality_score(chunk_text: str) -> dict:
    """
    Local heuristic quality score for a chunk — no API calls.

    Returns a score 0–100 and the individual signals used.
    """
    text = chunk_text.strip()
    if not text:
        return {"score": 0, "sentence_count": 0, "avg_sentence_length": 0,
                "starts_clean": False, "ends_clean": False, "information_density": 0}

    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 8]
    sent_count = max(len(sentences), 1)
    avg_sent_len = sum(len(s) for s in sentences) / sent_count

    starts_clean = bool(re.match(r"^[A-Z0-9\"\'\-\*\#\[]", text))
    ends_clean   = bool(re.search(r"[.!?][\"\')\]]?\s*$", text))

    words = text.lower().split()
    _STOP = {"the","a","an","and","or","but","in","on","at","to","for","of",
             "with","by","is","are","was","were","be","been","it","its","this",
             "that","these","those","from","into","also","as","if","so","than"}
    content_words = [w for w in words if w not in _STOP and len(w) > 2]
    density = len(content_words) / max(len(words), 1)

    completeness = min(1.0, sent_count / 3)

    score = int(
        starts_clean   * 15 +
        ends_clean     * 15 +
        min(avg_sent_len, 120) / 120 * 20 +
        density        * 25 +
        completeness   * 25
    )

    return {
        "score": score,
        "sentence_count": sent_count,
        "avg_sentence_length": round(avg_sent_len, 1),
        "starts_clean": starts_clean,
        "ends_clean": ends_clean,
        "information_density": round(density, 2),
    }


def _chunk_semantic(text: str, chunk_size: int, overlap: int) -> List[dict]:
    """
    Embedding-guided semantic chunking — one batch embedding call.
    Splits text into sentences, embeds them, then finds similarity drops
    (topic shifts) to determine natural chunk boundaries.
    Falls back to fixed-boundary if embedding unavailable.
    """
    try:
        import numpy as np
        from pipeline.embed import get_embeddings  # lazy to avoid circular import
    except ImportError:
        return _chunk_fixed_boundary(text, chunk_size, overlap)

    # 1. Split into sentences
    sentence_re = re.compile(r"(?<=[.!?])\s+(?=[A-Z\-\d\"\'])")
    sentences = [s.strip() for s in sentence_re.split(text) if s.strip()]
    if len(sentences) <= 2:
        return _chunk_fixed_boundary(text, chunk_size, overlap)

    # 2. Embed all sentences in one batch call
    try:
        embeddings = get_embeddings(sentences)
    except Exception:
        return _chunk_fixed_boundary(text, chunk_size, overlap)

    # 3. Consecutive cosine similarities
    def _cos(a, b):
        a, b = np.array(a), np.array(b)
        d = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / d) if d > 0 else 0.0

    sims = [_cos(embeddings[i], embeddings[i + 1]) for i in range(len(embeddings) - 1)]

    # 4. Breakpoints at similarity drops below (mean − 0.5 × std)
    mean_sim = sum(sims) / len(sims) if sims else 0.0
    variance = sum((s - mean_sim) ** 2 for s in sims) / max(len(sims), 1)
    std_sim = variance ** 0.5
    threshold = mean_sim - 0.5 * std_sim
    breakpoints = {i for i, s in enumerate(sims) if s < threshold}

    # 5. Group sentences into chunks respecting both topic breaks and chunk_size
    groups: List[List[str]] = []
    current: List[str] = []
    current_len = 0

    for i, sentence in enumerate(sentences):
        current.append(sentence)
        current_len += len(sentence) + 1
        is_last = (i == len(sentences) - 1)
        if (i in breakpoints or current_len >= chunk_size) and not is_last:
            groups.append(current)
            current = []
            current_len = 0

    if current:
        groups.append(current)

    # 6. Convert groups to chunk dicts with approximate positions
    result = []
    search_pos = 0
    for i, group in enumerate(groups):
        ct = " ".join(group).strip()
        if not ct:
            continue
        anchor = ct[:min(60, len(ct))]
        start = text.find(anchor, search_pos)
        start = start if start != -1 else search_pos
        end = min(start + len(ct), len(text))
        result.append(_make(ct, i, start, end))
        search_pos = max(start, search_pos)

    return result if result else _chunk_fixed_boundary(text, chunk_size, overlap)


def _find_boundary(text: str, pos: int, window: int) -> int:
    search_start = max(0, pos - window)
    segment = text[search_start:pos]

    idx = segment.rfind("\n\n")
    if idx != -1:
        return search_start + idx + 2

    for delim in (". ", "! ", "? ", ".\n", "!\n", "?\n"):
        idx = segment.rfind(delim)
        if idx != -1:
            return search_start + idx + len(delim)

    return 0
