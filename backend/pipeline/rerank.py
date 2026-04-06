import os
import json
import re

from google import genai
from google.genai import types

from .retry import with_retry
from .rate_limiter import wait_for_rate_limit


def rerank_by_vector_score(chunks: list) -> list:
    """
    Free reranking: re-sort chunks by their raw Qdrant cosine score
    (vector_score) instead of the RRF fusion score.
    No API calls — instant.
    """
    ranked = sorted(chunks, key=lambda c: c.get("vector_score", 0.0), reverse=True)
    for i, c in enumerate(ranked):
        c["rerank_position"] = i + 1
        c["rerank_method"] = "vector_score"
    return ranked


def rerank_by_llm(query: str, chunks: list) -> list:
    """
    LLM reranking: one Gemini call ranks chunk indices by relevance.
    Falls back to vector_score order on parse failure.
    """
    if not chunks:
        return chunks

    api_key = os.environ["GEMINI_API_KEY"]
    # model   = os.getenv("GENERATION_MODEL", "gemini-2.5-flash")
    model   = os.getenv("gemini-2.0-flash")  # smaller model for faster reranking
    client  = genai.Client(api_key=api_key)

    passages = "\n".join(
        f"[{i + 1}] {c['text'][:220]}" for i, c in enumerate(chunks)
    )
    prompt = (
        f"Rank the passages below by relevance to the query.\n"
        f"Output ONLY a JSON array of 1-based indices, most relevant first.\n\n"
        f"Query: {query}\n\nPassages:\n{passages}\n\n"
        f"Output (JSON array only):"
    )

    config = types.GenerateContentConfig(
        max_output_tokens=120,
        temperature=0.0,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )

    try:
        wait_for_rate_limit()
        response = with_retry(lambda: client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        ))
        raw = response.text or ""
        match = re.search(r"\[[\d,\s]+\]", raw)
        if match:
            ranking = json.loads(match.group())
            valid = [i for i in ranking if 1 <= i <= len(chunks)]
            seen = set(valid)
            for i in range(1, len(chunks) + 1):
                if i not in seen:
                    valid.append(i)
            reranked = []
            for pos, idx in enumerate(valid):
                chunk = dict(chunks[idx - 1])
                chunk["rerank_position"] = pos + 1
                chunk["rerank_method"] = "llm"
                reranked.append(chunk)
            return reranked
    except Exception:
        pass

    return rerank_by_vector_score(chunks)
