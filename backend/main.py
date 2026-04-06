import json
import os
import time
import uuid
import warnings
from typing import List, Optional

# RAGAS uses concurrent.futures threading internally; semaphores are released by
# the OS on exit but Python's resource_tracker emits a noisy shutdown warning.
warnings.filterwarnings("ignore", message="resource_tracker.*semaphore")

from pipeline import evaluator as evaluate_mod
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

load_dotenv()

from pipeline import ingest, chunk as chunk_mod, embed as embed_mod
from pipeline import store as store_mod, retrieve as retrieve_mod, generate as generate_mod
from pipeline import transform as transform_mod, rerank as rerank_mod
from pipeline.graph import PIPELINE_GRAPH
from pipeline.tracing import configure_tracing

configure_tracing()

app = FastAPI(title="RAG Pipeline API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_state = {
    "documents": {},
    "chunks": {},
    "queries_run": 0,
}

# ── Request models ───────────────────────────────────────────────

class ChunkRequest(BaseModel):
    doc_id: str
    text: str
    chunk_size: int = 256
    overlap: int = 50
    strategy: str = "fixed_boundary"
    include_quality: bool = False

class RecommendRequest(BaseModel):
    text: str

class EmbedRequest(BaseModel):
    doc_id: str
    chunks: List[dict]

class StoreRequest(BaseModel):
    doc_id: str
    chunks: List[dict]
    embeddings: List[List[float]]

class TransformRequest(BaseModel):
    query: str

class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 5
    deduplicate: bool = False
    use_transformed_query: Optional[str] = None   # pass HyDE text if toggled

class RerankRequest(BaseModel):
    query: str
    chunks: List[dict]
    method: str = "vector_score"   # "vector_score" | "llm"

class GenerateRequest(BaseModel):
    query: str
    chunks: List[dict]
    max_vector_score: float = 1.0

class EvaluateRequest(BaseModel):
    query: str
    response: str
    chunks: List[dict]

class PipelineRunRequest(BaseModel):
    query: str
    top_k: int = 5
    deduplicate: bool = False
    use_hyde: bool = False
    rerank_method: str = "vector_score"  # "vector_score" | "llm"

# ── Helpers ──────────────────────────────────────────────────────

def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)

# ── Endpoints ────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    allowed = {".pdf", ".txt", ".csv"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: .pdf .txt .csv")

    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(400, "File exceeds 10 MB limit")

    t0 = time.perf_counter()
    try:
        result = ingest.parse_file(file.filename, content)
    except Exception as exc:
        raise HTTPException(500, f"Failed to parse file: {exc}")

    doc_id = uuid.uuid4().hex[:8]
    result["doc_id"] = doc_id
    result["latency_ms"] = _ms(t0)
    _state["documents"][doc_id] = result
    return result


@app.post("/api/chunk/recommend")
def recommend_chunk_strategy(req: RecommendRequest):
    if not req.text.strip():
        raise HTTPException(400, "Text is empty")
    return chunk_mod.recommend_strategy(req.text)


@app.post("/api/chunk")
def chunk_document(req: ChunkRequest):
    if not req.text.strip():
        raise HTTPException(400, "Text is empty")
    if req.chunk_size < 64 or req.chunk_size > 2048:
        raise HTTPException(400, "chunk_size must be between 64 and 2048")
    if req.overlap < 0 or req.overlap >= req.chunk_size:
        raise HTTPException(400, "overlap must be ≥ 0 and < chunk_size")
    if req.strategy not in chunk_mod.STRATEGIES:
        raise HTTPException(400, f"Unknown strategy '{req.strategy}'.")

    t0 = time.perf_counter()
    chunks = chunk_mod.chunk_text(req.text, req.chunk_size, req.overlap, req.strategy)

    if req.include_quality:
        for c in chunks:
            c["quality"] = chunk_mod.quality_score(c["text"])

    _state["chunks"][req.doc_id] = chunks
    return {
        "doc_id": req.doc_id,
        "chunks": chunks,
        "count": len(chunks),
        "chunk_size": req.chunk_size,
        "overlap": req.overlap,
        "strategy": req.strategy,
        "latency_ms": _ms(t0),
    }


@app.post("/api/embed")
def embed_chunks(req: EmbedRequest):
    if not req.chunks:
        raise HTTPException(400, "No chunks provided")

    t0 = time.perf_counter()
    try:
        full_embeddings = embed_mod.get_embeddings([c["text"] for c in req.chunks])
    except Exception as exc:
        raise HTTPException(500, f"Embedding failed: {exc}")

    dims = len(full_embeddings[0]) if full_embeddings else 0
    return {
        "doc_id": req.doc_id,
        "embeddings_preview": [e[:32] for e in full_embeddings],
        "full_embeddings": full_embeddings,
        "dims": dims,
        "model": os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        "count": len(full_embeddings),
        "latency_ms": _ms(t0),
    }


@app.post("/api/store")
def store_vectors(req: StoreRequest):
    if not req.chunks or not req.embeddings:
        raise HTTPException(400, "Both chunks and embeddings are required")
    if len(req.chunks) != len(req.embeddings):
        raise HTTPException(400, "chunks and embeddings length mismatch")

    t0 = time.perf_counter()
    try:
        stored = store_mod.store_vectors(req.doc_id, req.chunks, req.embeddings)
        info = store_mod.get_collection_info()
    except Exception as exc:
        raise HTTPException(500, f"Store failed: {exc}")

    return {
        "doc_id": req.doc_id,
        "vectors_stored": stored,
        "total_vectors": info["vectors_count"],
        "collection": info["collection"],
        "status": "stored",
        "latency_ms": _ms(t0),
    }


@app.post("/api/transform")
def transform_query(req: TransformRequest):
    """HyDE query transformation — generate a hypothetical document for better retrieval."""
    if not req.query.strip():
        raise HTTPException(400, "Query is empty")
    t0 = time.perf_counter()
    try:
        result = transform_mod.transform_query(req.query)
    except Exception as exc:
        raise HTTPException(500, f"Transform failed: {exc}")
    result["latency_ms"] = _ms(t0)
    return result


@app.post("/api/retrieve")
def retrieve(req: RetrieveRequest):
    """Hybrid BM25 + vector search with RRF fusion. Optionally deduplicates results."""
    if not req.query.strip():
        raise HTTPException(400, "Query is empty")

    # Use transformed (HyDE) query text for embedding if provided
    search_query = req.use_transformed_query or req.query

    t0 = time.perf_counter()
    try:
        result = retrieve_mod.retrieve(search_query, req.top_k, req.deduplicate)
        _state["queries_run"] += 1
    except Exception as exc:
        raise HTTPException(500, f"Retrieval failed: {exc}")

    result["latency_ms"] = _ms(t0)
    result["searched_with"] = "transformed" if req.use_transformed_query else "original"
    return result


@app.post("/api/rerank")
def rerank_chunks(req: RerankRequest):
    """Rerank retrieved chunks by vector score or LLM judgment."""
    if not req.chunks:
        raise HTTPException(400, "No chunks to rerank")

    t0 = time.perf_counter()
    try:
        if req.method == "llm":
            reranked = rerank_mod.rerank_by_llm(req.query, req.chunks)
        else:
            reranked = rerank_mod.rerank_by_vector_score(req.chunks)
    except Exception as exc:
        raise HTTPException(500, f"Reranking failed: {exc}")

    return {
        "chunks": reranked,
        "method": req.method,
        "latency_ms": _ms(t0),
    }


@app.post("/api/generate")
def generate(req: GenerateRequest):
    """Generate a grounded response with citations."""
    if not req.query.strip():
        raise HTTPException(400, "Query is empty")
    if not req.chunks:
        raise HTTPException(400, "No context chunks provided")

    t0 = time.perf_counter()
    try:
        result = generate_mod.generate(req.query, req.chunks, max_vector_score=req.max_vector_score)
    except Exception as exc:
        raise HTTPException(500, f"Generation failed: {exc}")

    result["latency_ms"] = _ms(t0)
    return result


@app.post("/api/generate/stream")
async def generate_stream(req: GenerateRequest):
    """SSE streaming generation — yields tokens as they arrive from Gemini."""
    if not req.query.strip():
        raise HTTPException(400, "Query is empty")
    if not req.chunks:
        raise HTTPException(400, "No context chunks provided")

    async def event_stream():
        try:
            for token in generate_mod.generate_stream(
                req.query, req.chunks, max_vector_score=req.max_vector_score
            ):
                yield f"data: {json.dumps({'token': token})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/evaluate")
def evaluate(req: EvaluateRequest):
    """RAGAS-style evaluation: answer relevance, context relevance, groundedness."""
    if not req.query.strip() or not req.response.strip():
        raise HTTPException(400, "Query and response are required")
    if not req.chunks:
        raise HTTPException(400, "No chunks provided")

    t0 = time.perf_counter()
    try:
        result = evaluate_mod.evaluate(req.query, req.response, req.chunks)
    except Exception as exc:
        raise HTTPException(500, f"Evaluation failed: {exc}")

    result["latency_ms"] = _ms(t0)
    return result


@app.post("/api/pipeline/run")
async def pipeline_run(req: PipelineRunRequest):
    """
    Run the full query pipeline (transform → retrieve → rerank → generate) as a
    LangGraph graph and stream per-stage and per-token SSE events.

    SSE event shapes:
        {"type": "stage", "stage": "retrieve", "status": "start"}
        {"type": "stage", "stage": "retrieve", "status": "end", "data": {...}}
        {"type": "token", "token": "..."}   (during generate node only)
        {"type": "error", "error": "..."}
        data: [DONE]
    """
    if not req.query.strip():
        raise HTTPException(400, "Query is empty")

    initial_state = {
        "query": req.query,
        "top_k": req.top_k,
        "deduplicate": req.deduplicate,
        "use_hyde": req.use_hyde,
        "rerank_method": req.rerank_method,
        "search_query": req.query,
        "transformed_query": None,
        "retrieved_chunks": [],
        "max_vector_score": 0.0,
        "reranked_chunks": [],
        "response": "",
        "citations": [],
        "tokens_in": 0,
        "tokens_out": 0,
        "confidence": 0.0,
        "is_relevant": False,
    }

    async def event_stream():
        try:
            async for event in PIPELINE_GRAPH.astream_events(initial_state, version="v2"):
                node_name = event.get("metadata", {}).get("langgraph_node")
                if not node_name:
                    continue

                ev_type = event["event"]

                if ev_type == "on_chain_start":
                    yield f"data: {json.dumps({'type': 'stage', 'stage': node_name, 'status': 'start'})}\n\n"

                elif ev_type == "on_chain_end":
                    raw_output = event["data"].get("output", {})
                    # Strip large embedding arrays to keep SSE payload small
                    safe_output = {
                        k: v for k, v in (raw_output or {}).items()
                        if k not in ("query_embedding_preview",)
                    } if isinstance(raw_output, dict) else {}
                    yield f"data: {json.dumps({'type': 'stage', 'stage': node_name, 'status': 'end', 'data': safe_output})}\n\n"

                elif ev_type == "on_llm_stream" and node_name == "generate":
                    chunk = event["data"].get("chunk", "")
                    token = chunk.content if hasattr(chunk, "content") else str(chunk)
                    if token:
                        yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"

        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/reset")
def reset_session():
    try:
        store_mod.clear_collection()
    except Exception as exc:
        raise HTTPException(500, f"Reset failed: {exc}")
    _state["documents"].clear()
    _state["chunks"].clear()
    _state["queries_run"] = 0
    return {"status": "reset"}


@app.get("/api/models")
def list_models():
    try:
        return {
            "embedding_models": embed_mod.list_embedding_models(),
            "generation_models": generate_mod.list_generation_models(),
        }
    except Exception as exc:
        raise HTTPException(500, f"Failed to list models: {exc}")


@app.get("/api/stats")
def stats():
    try:
        info = store_mod.get_collection_info()
        all_chunks = store_mod.scroll_all_chunks()
        unique_docs = len({c["doc_id"] for c in all_chunks})
        total_chunks = len(all_chunks)
        vectors_count = info["vectors_count"]
    except Exception:
        vectors_count = 0
        unique_docs = len(_state["documents"])
        total_chunks = sum(len(v) for v in _state["chunks"].values())

    return {
        "documents": unique_docs,
        "chunks": total_chunks,
        "vectors": vectors_count,
        "dims": 3072,
        "queries_run": _state["queries_run"],
        "embedding_model": os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        "llm_model": os.getenv("GENERATION_MODEL", "gemini-2.5-flash"),
        "index_algorithm": "HNSW",
        "distance_metric": "cosine",
    }
