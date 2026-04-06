"""
LangGraph node functions for the RAG pipeline query graph.

Each node takes the current PipelineState and returns a partial state update
(a dict with only the keys it modifies). LangGraph merges updates automatically.

Nodes:
    transform_node  — HyDE query transformation (optional)
    retrieve_node   — Hybrid dense + BM25 retrieval with RRF fusion
    rerank_node     — Vector score or LLM reranking
    generate_node   — Grounded response generation (streaming-capable)
"""
import re
from typing import Any

from langchain_core.runnables import RunnableLambda

from . import transform as transform_mod
from . import retrieve as retrieve_mod
from . import rerank as rerank_mod
from . import generate as generate_mod


# ── transform_node ─────────────────────────────────────────────────────────────

def transform_node(state: dict) -> dict:
    """
    HyDE transformation — generate a hypothetical passage to embed instead of
    the raw query. Skipped when use_hyde=False (passes query through unchanged).
    """
    if not state.get("use_hyde", False):
        return {
            "search_query": state["query"],
            "transformed_query": None,
        }

    result = transform_mod.transform_query(state["query"])
    return {
        "search_query": result["hypothetical"],
        "transformed_query": result["hypothetical"],
    }


# ── retrieve_node ──────────────────────────────────────────────────────────────

def retrieve_node(state: dict) -> dict:
    """
    Hybrid retrieval: dense vector search (Qdrant) + BM25 sparse search,
    fused with Reciprocal Rank Fusion.
    """
    result = retrieve_mod.retrieve(
        query=state["search_query"],
        top_k=state.get("top_k", 5),
        deduplicate=state.get("deduplicate", False),
    )
    return {
        "retrieved_chunks": result["results"],
        "max_vector_score": result["max_vector_score"],
    }


# ── rerank_node ────────────────────────────────────────────────────────────────

def rerank_node(state: dict) -> dict:
    """
    Rerank retrieved chunks. Uses vector score sort (free, instant) by default;
    switches to LLM reranking when rerank_method="llm".
    """
    chunks = state.get("retrieved_chunks", [])
    method = state.get("rerank_method", "vector_score")

    if method == "llm":
        reranked = rerank_mod.rerank_by_llm(state["query"], chunks)
    else:
        reranked = rerank_mod.rerank_by_vector_score(chunks)

    return {"reranked_chunks": reranked}


# ── generate_node ──────────────────────────────────────────────────────────────

def _generate_fn(state: dict) -> dict:
    """
    Generate a grounded response with inline citations.
    Accumulates streamed tokens so the full response is available in state.
    Token-level streaming is surfaced by astream_events() because this function
    is wrapped in RunnableLambda below.
    """
    chunks = state.get("reranked_chunks", [])
    max_vector_score = state.get("max_vector_score")

    tokens: list[str] = []
    for token in generate_mod.generate_stream(
        query=state["query"],
        chunks=chunks,
        max_vector_score=max_vector_score,
    ):
        tokens.append(token)

    full_text = "".join(tokens)

    # Extract citations from accumulated response
    used = sorted(
        {
            int(m)
            for m in re.findall(r"\[(\d+)\]", full_text)
            if 1 <= int(m) <= len(chunks)
        }
    )

    is_relevant = max_vector_score is None or max_vector_score >= generate_mod.RELEVANCE_THRESHOLD
    confidence = round(min(0.97, 0.55 + 0.1 * len(used)), 2)
    if not is_relevant:
        confidence = round(min(confidence, 0.30), 2)

    return {
        "response": full_text,
        "citations": used,
        "confidence": confidence,
        "is_relevant": is_relevant,
        # token counts not available from streaming path; set to 0
        "tokens_in": 0,
        "tokens_out": len(tokens),
    }


# Wrap in RunnableLambda so astream_events(version="v2") propagates
# on_llm_new_token events from the nested ChatGoogleGenerativeAI.stream() call
generate_node = RunnableLambda(_generate_fn)
