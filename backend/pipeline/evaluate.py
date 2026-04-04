"""
RAGAS evaluation using ragas 0.4.x with native Gemini providers.

LLM:        llm_factory() via LiteLLM adapter → gemini/gemini-2.5-flash
Embeddings: ragas.embeddings.GoogleEmbeddings with google-genai client (batch mode)

Rate-limit strategy: each metric runs in its own ragas_evaluate() call with a
15-second gap between them, keeping concurrent Gemini calls to 1 and staying
well within the free-tier 5 RPM limit.
"""

import math
import os
import time

from google import genai
from litellm import OpenAI as LiteLLMClient
from ragas import evaluate as ragas_evaluate, EvaluationDataset, SingleTurnSample
from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings
from ragas.metrics._answer_relevance import AnswerRelevancy
from ragas.metrics._context_precision import ContextPrecision
from ragas.metrics._faithfulness import Faithfulness
from ragas.run_config import RunConfig

from .rate_limiter import wait_for_rate_limit

# Single worker + generous timeout per-metric call
_RUN_CONFIG = RunConfig(max_workers=1, timeout=120)

# Gap between metric calls — Faithfulness makes 2-3 sub-calls, 15s keeps us
# under the 5 RPM free-tier limit
_METRIC_DELAY = 15.0


def _get_llm():
    """
    ragas LLM via LiteLLM adapter — the officially recommended path for Gemini
    in ragas 0.4.x. LiteLLM routes 'gemini/...' model names to the Google AI
    backend automatically using GEMINI_API_KEY from the environment.
    """
    api_key = os.environ["GEMINI_API_KEY"]
    model   = os.getenv("GENERATION_MODEL", "gemini-2.5-flash")
    client  = LiteLLMClient(api_key=api_key)
    return llm_factory(f"gemini/{model}", client=client, max_tokens=2048, temperature=0.0)


def _get_embeddings():
    """
    ragas native GoogleEmbeddings using google-genai Client (new SDK).
    Passes a genai.Client so GoogleEmbeddings uses the batch embed path
    (_embed_texts_genai with new SDK), which is faster and more reliable
    than the LangchainEmbeddingsWrapper fallback.
    """
    api_key = os.environ["GEMINI_API_KEY"]
    model   = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    client  = genai.Client(api_key=api_key)
    return GoogleEmbeddings(client=client, model=model)


def _run_metric(metric, dataset) -> "float | None":
    """Run a single metric in isolation. Returns the score or None on failure."""
    try:
        result = ragas_evaluate(
            dataset=dataset,
            metrics=[metric],
            run_config=_RUN_CONFIG,
            show_progress=False,
            raise_exceptions=False,
        )
        scores = result.scores[0] if result.scores else {}
        for val in scores.values():
            return _safe(val)
    except Exception:
        return None
    return None


def evaluate(query: str, response: str, chunks: list) -> dict:
    """
    Run RAGAS evaluation on a single query/response/context sample.
    Each metric is evaluated separately with a delay to respect the 5 RPM limit.
    """
    retrieved_contexts = [c["text"] for c in chunks]

    sample = SingleTurnSample(
        user_input=query,
        response=response,
        retrieved_contexts=retrieved_contexts,
        # Use the generated response as reference for ContextPrecision.
        # Using the bare query string causes CP to always score 0 because the
        # LLM judges chunks against a question string rather than an answer.
        reference=response,
    )
    dataset = EvaluationDataset(samples=[sample])

    llm = _get_llm()
    emb = _get_embeddings()

    # ── Run each metric individually with a cooldown between calls ─────────────
    wait_for_rate_limit()
    answer_relevance = _run_metric(AnswerRelevancy(llm=llm, embeddings=emb), dataset)

    time.sleep(_METRIC_DELAY)
    wait_for_rate_limit()
    context_precision = _run_metric(ContextPrecision(llm=llm), dataset)

    time.sleep(_METRIC_DELAY)
    wait_for_rate_limit()
    faithfulness = _run_metric(Faithfulness(llm=llm), dataset)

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
