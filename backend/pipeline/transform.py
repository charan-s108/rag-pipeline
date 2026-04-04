import os
import re

from google import genai
from google.genai import types

from .retry import with_retry
from .rate_limiter import wait_for_rate_limit


def _build_prompt(query: str) -> str:
    return (
        "Write a concise 2-3 sentence passage that directly answers the question below. "
        "Write as factual prose, as if it came from a reference document. "
        "Do not address the reader or acknowledge the question — just write the passage.\n\n"
        f"Question: {query}\n\nPassage:"
    )


def transform_query(query: str) -> dict:
    """
    HyDE (Hypothetical Document Embeddings): generate a short hypothetical
    passage that would answer the query, then return both for the caller
    to choose which to embed for retrieval.
    """
    api_key = os.environ["GEMINI_API_KEY"]
    model   = os.getenv("GENERATION_MODEL", "gemini-2.5-flash")
    client  = genai.Client(api_key=api_key)

    config = types.GenerateContentConfig(
        max_output_tokens=400,
        temperature=0.2,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )

    wait_for_rate_limit()
    response = with_retry(lambda: client.models.generate_content(
        model=model,
        contents=_build_prompt(query),
        config=config,
    ))

    hypothetical = response.text or ""
    hypothetical = re.sub(r"^Passage:\s*", "", hypothetical.strip(), flags=re.IGNORECASE).strip()

    return {
        "original": query,
        "hypothetical": hypothetical,
        "method": "HyDE",
    }
