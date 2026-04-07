"""
LLM-as-a-Judge evaluation using Gemini API directly.

Scores the RAG output on three axes:
  - answer_relevance:  Does the response directly address the query?
  - context_relevance: Were the retrieved chunks actually useful?
  - groundedness:      Are all claims in the response grounded in the context?

Returns a single eval_score (mean of the three) plus per-chunk relevance flags.
"""

import json
import os
import re

from google import genai
from google.genai import types

from .rate_limiter import wait_for_rate_limit
from .retry import with_retry


def evaluate(query: str, response: str, chunks: list) -> dict:
    """
    Gemini LLM-as-a-Judge evaluation.
    Makes one Gemini API call that scores all three metrics in a single prompt.
    """
    try:
        api_key = os.environ["GEMINI_API_KEY"]
        model   = os.getenv("GENERATION_MODEL", "gemini-2.0-flash")
        client  = genai.Client(api_key=api_key)

        formatted_chunks = "\n".join(
            f"[Chunk {i + 1}]: {c.get('text', '')}" for i, c in enumerate(chunks)
        )

        prompt = f"""Act as a strict RAG quality auditor. Evaluate the response given the query and context chunks.

QUERY: {query}

RESPONSE: {response}

CONTEXT CHUNKS:
{formatted_chunks}

EVALUATION CRITERIA:
1. answer_relevance (0.0-1.0): Does the response directly and completely address the query?
2. groundedness (0.0-1.0): Are ALL claims in the response supported by the context chunks? Penalise hallucinations.
3. context_relevance (0.0-1.0): How many of the retrieved chunks were actually necessary to produce this response? Be strict — if a chunk wasn't used, it's not relevant.
4. per_chunk_relevance: For each chunk, output 1 if it contributed to the response, 0 if not.

Return ONLY a valid JSON object with no additional text:
{{
    "answer_relevance": <float 0.0-1.0>,
    "groundedness": <float 0.0-1.0>,
    "context_relevance": <float 0.0-1.0>,
    "per_chunk_relevance": [<0 or 1 for each chunk in order>]
}}"""

        config = types.GenerateContentConfig(
            max_output_tokens=256,
            temperature=0.0,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )

        wait_for_rate_limit()
        res = with_retry(
            lambda: client.models.generate_content(
                model=model, contents=prompt, config=config
            )
        )

        raw_text = (res.text or "").strip()
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            raise ValueError(f"Judge returned no JSON: {raw_text[:200]}")

        scores = json.loads(match.group())

        ar  = float(scores.get("answer_relevance", 0))
        fa  = float(scores.get("groundedness", 0))
        cp  = float(scores.get("context_relevance", 0))
        bits = scores.get("per_chunk_relevance", [1] * len(chunks))

        avg = round((ar + cp + fa) / 3, 3)

        return {
            "answer_relevance":           round(ar, 3),
            "context_relevance":          round(cp, 3),
            "groundedness":               round(fa, 3),
            "eval_score":                 avg,
            "context_relevance_per_chunk": bits,
            "metric_names": {
                "answer_relevance":  "Answer Relevancy (Gemini Judge)",
                "context_relevance": "Context Precision (Gemini Judge)",
                "groundedness":      "Faithfulness (Gemini Judge)",
            },
        }

    except Exception as exc:
        return {"error": str(exc), "eval_score": 0.0}
