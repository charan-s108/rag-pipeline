import os
import re
from typing import List, Optional

from google import genai
from google.genai import types

from .retry import with_retry
from .rate_limiter import wait_for_rate_limit

RELEVANCE_THRESHOLD = 0.40


def _get_model() -> str:
    return os.getenv("GENERATION_MODEL", "gemini-2.5-flash")


def _api_key() -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY is not set in environment")
    return key


def _client() -> genai.Client:
    return genai.Client(api_key=_api_key())


_CHUNK_CHAR_LIMIT = 600  # chars per chunk in prompt — keeps input tokens lean


def _build_prompt(query: str, chunks: List[dict], max_vector_score: Optional[float]) -> str:
    context_blocks = [
        f"[Source {i + 1}]\n{c['text'][:_CHUNK_CHAR_LIMIT]}"
        for i, c in enumerate(chunks)
    ]
    context = "\n\n---\n\n".join(context_blocks)
    is_relevant = max_vector_score is None or max_vector_score >= RELEVANCE_THRESHOLD

    if is_relevant:
        relevance_instruction = (
            "The retrieved context is semantically relevant to the question. "
            "Synthesize the information to construct a well-reasoned, coherent answer."
        )
    else:
        relevance_instruction = (
            f"WARNING: The retrieved context has a low relevance score ({max_vector_score:.2f}), "
            f"which is below the threshold of {RELEVANCE_THRESHOLD}. "
            "The context may not contain information relevant to this question. "
            "If the context does not actually answer the question, you MUST clearly state: "
            "'The knowledge base does not contain relevant information to answer this question.' "
            "Do NOT speculate, hallucinate, or answer from general knowledge outside the context."
        )

    return f"""You are a knowledge base assistant that answers questions strictly from retrieved context.

{relevance_instruction}

INSTRUCTIONS:
- Answer ONLY from the provided context — never from general knowledge.
- If the context does not contain enough information, explicitly say so.
- Synthesize ideas — do NOT copy sentences verbatim. Explain and connect concepts.
- Cite sources inline using [1], [2], etc. after each claim. Use [1][3] for multiple sources.
- Write in clear, natural prose.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""


def generate(query: str, chunks: List[dict], max_vector_score: Optional[float] = None) -> dict:
    model = _get_model()
    is_relevant = max_vector_score is None or max_vector_score >= RELEVANCE_THRESHOLD
    client = _client()
    prompt = _build_prompt(query, chunks, max_vector_score)

    config = types.GenerateContentConfig(max_output_tokens=1024)

    wait_for_rate_limit()
    response = with_retry(lambda: client.models.generate_content(
        model=model,
        contents=prompt,
        config=config,
    ))

    response_text = response.text or ""

    used = sorted(
        {
            int(m)
            for m in re.findall(r"\[(\d+)\]", response_text)
            if 1 <= int(m) <= len(chunks)
        }
    )

    meta = response.usage_metadata
    tokens_in  = getattr(meta, "prompt_token_count", 0) or 0
    tokens_out = getattr(meta, "candidates_token_count", 0) or 0

    confidence = round(min(0.97, 0.55 + 0.1 * len(used)), 2)
    if not is_relevant:
        confidence = round(min(confidence, 0.30), 2)

    return {
        "response": response_text,
        "citations": used,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "model": model,
        "confidence": confidence,
        "is_relevant": is_relevant,
        "max_vector_score": max_vector_score,
    }


def generate_stream(query: str, chunks: List[dict], max_vector_score: Optional[float] = None):
    """Yields text tokens one at a time via the raw genai streaming API."""
    model = _get_model()
    client = _client()
    prompt = _build_prompt(query, chunks, max_vector_score)
    config = types.GenerateContentConfig(max_output_tokens=1024)

    wait_for_rate_limit()
    for chunk in client.models.generate_content_stream(
        model=model,
        contents=prompt,
        config=config,
    ):
        if chunk.text:
            yield chunk.text


def list_generation_models() -> List[dict]:
    """Return all models that support generateContent."""
    client = _client()
    models = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", []) or []
        if "generateContent" in str(actions):
            models.append({"name": m.name, "display_name": getattr(m, "display_name", "")})
    return models
