import os
import json
import re
from google import genai
from google.genai.types import GenerateContentConfig, ThinkingConfig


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
    LLM reranking: one Gemini call asks the model to rank chunk indices by
    relevance to the query. Falls back to vector_score order on parse failure.
    Uses ~200-400 tokens total — free tier compatible.
    """
    if not chunks:
        return chunks

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    model = os.getenv("GENERATION_MODEL", "gemini-2.5-flash")

    passages = "\n".join(
        f"[{i + 1}] {c['text'][:220]}" for i, c in enumerate(chunks)
    )

    prompt = (
        f"Rank the passages below by relevance to the query.\n"
        f"Output ONLY a JSON array of 1-based indices, most relevant first.\n\n"
        f"Query: {query}\n\nPassages:\n{passages}\n\n"
        f"Output (JSON array only):"
    )

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=GenerateContentConfig(
            max_output_tokens=120,
            temperature=0.0,
            thinking_config=ThinkingConfig(thinking_budget=0),
        ),
        )
        raw = response.text.strip()
        match = re.search(r"\[[\d,\s]+\]", raw)
        if match:
            ranking = json.loads(match.group())
            # Validate and fill any missing indices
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

    # Fallback to vector score
    return rerank_by_vector_score(chunks)
