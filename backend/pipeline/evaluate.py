"""
RAGAS evaluation using the official ragas library (v0.4.x).

Metrics:
  answer_relevance  — AnswerRelevancy  (query vs response embedding cosine)
  context_relevance — ContextPrecision (how much retrieved context is useful)
  groundedness      — Faithfulness     (response claims grounded in context)

LLM + Embeddings: Google Gemini via ragas native providers.
"""

import os
import math

from ragas import evaluate as ragas_evaluate, EvaluationDataset, SingleTurnSample
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, Faithfulness
from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings

from google import genai as _genai


def _get_llm():
    """Build a ragas-compatible InstructorLLM backed by Gemini."""
    client = _genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    model = os.getenv("GENERATION_MODEL", "gemini-2.0-flash")
    return llm_factory(model, client=client)


def _get_embeddings():
    """Build ragas GoogleEmbeddings using the genai.Client."""
    client = _genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    emb_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    return GoogleEmbeddings(client=client, model=emb_model)


def evaluate(query: str, response: str, chunks: list) -> dict:
    """
    Run ragas evaluation on a single query/response/context sample.

    Args:
        query:    The user's original question.
        response: The generated answer.
        chunks:   List of retrieved chunk dicts with at least a 'text' key.

    Returns:
        dict with keys: answer_relevance, context_relevance, groundedness,
                        ragas_score, context_relevance_per_chunk.
    """
    retrieved_contexts = [c["text"] for c in chunks]

    sample = SingleTurnSample(
        user_input=query,
        response=response,
        retrieved_contexts=retrieved_contexts,
        # ContextPrecision needs a reference; use query as lightweight stand-in
        # (no ground-truth answers available in our pipeline)
        reference=query,
    )

    dataset = EvaluationDataset(samples=[sample])

    llm = _get_llm()
    emb = _get_embeddings()

    metrics = [
        AnswerRelevancy(llm=llm, embeddings=emb),
        ContextPrecision(llm=llm),
        Faithfulness(llm=llm),
    ]

    try:
        result = ragas_evaluate(
            dataset=dataset,
            metrics=metrics,
            show_progress=False,
            raise_exceptions=False,
        )
        scores = result.scores[0] if result.scores else {}
    except Exception as exc:
        return {"error": str(exc)}

    answer_relevance  = _safe(scores.get("answer_relevancy"))
    context_precision = _safe(scores.get("context_precision"))
    faithfulness      = _safe(scores.get("faithfulness"))

    ar = answer_relevance  or 0.0
    cp = context_precision or 0.0
    fa = faithfulness      or 0.0
    ragas_score = round((ar + cp + fa) / 3, 3)

    return {
        "answer_relevance":            answer_relevance,
        "context_relevance":           context_precision,
        "groundedness":                faithfulness,
        "ragas_score":                 ragas_score,
        "context_relevance_per_chunk": [],
        "metric_names": {
            "answer_relevance":  "Answer Relevancy (ragas)",
            "context_relevance": "Context Precision (ragas)",
            "groundedness":      "Faithfulness (ragas)",
        },
    }


def _safe(val) -> "float | None":
    """Convert ragas score (may be NaN or None) to a clean float or None."""
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, 3) if not math.isnan(f) else None
    except (TypeError, ValueError):
        return None
