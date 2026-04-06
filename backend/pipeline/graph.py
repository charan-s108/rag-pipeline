"""
LangGraph pipeline graph for the RAG pipeline.

Orchestrates the query-side stages (transform → retrieve → rerank → generate)
as a typed StateGraph. The ingestion-side stages (ingest, chunk, embed, store)
remain as individual FastAPI endpoints because they are interactive — the user
configures each step before running it.

Usage:
    from pipeline.graph import PIPELINE_GRAPH
    # Invoke synchronously
    result = PIPELINE_GRAPH.invoke(initial_state)
    # Stream events for SSE
    async for event in PIPELINE_GRAPH.astream_events(initial_state, version="v2"):
        ...
"""
from typing import List, Optional
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END

from .graph_nodes import transform_node, retrieve_node, rerank_node, generate_node


class PipelineState(TypedDict):
    # ── Inputs ────────────────────────────────────────────────────────────────
    query: str
    top_k: int
    deduplicate: bool
    use_hyde: bool
    rerank_method: str          # "vector_score" | "llm"

    # ── Stage outputs (populated as the graph progresses) ─────────────────────
    search_query: str           # Original query or HyDE hypothetical
    transformed_query: Optional[str]

    retrieved_chunks: List[dict]
    max_vector_score: float

    reranked_chunks: List[dict]

    response: str
    citations: List[int]
    tokens_in: int
    tokens_out: int
    confidence: float
    is_relevant: bool


def build_pipeline_graph():
    """
    Assemble and compile the query pipeline as a LangGraph StateGraph.

    Topology:
        START → transform → retrieve → rerank → generate → END
    """
    g = StateGraph(PipelineState)

    g.add_node("transform", transform_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("rerank", rerank_node)
    g.add_node("generate", generate_node)

    g.add_edge(START, "transform")
    g.add_edge("transform", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "generate")
    g.add_edge("generate", END)

    return g.compile()


# Compiled singleton — imported by main.py for the /api/pipeline/run endpoint
PIPELINE_GRAPH = build_pipeline_graph()
