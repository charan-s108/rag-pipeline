import os
import uuid
from typing import List, Optional

from qdrant_client import QdrantClient, models as qmodels
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain_qdrant import QdrantVectorStore
from langchain_core.embeddings import Embeddings

COLLECTION_NAME = "rag_pipeline"
VECTOR_SIZE = 3072
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

_qdrant_client: Optional[QdrantClient] = None


class _NoOpEmbeddings(Embeddings):
    """Placeholder embedder — we always supply pre-computed vectors, so this is never called."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return []

    def embed_query(self, text: str) -> List[float]:
        return []


def get_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(url=QDRANT_URL)
    return _qdrant_client


def _get_vector_store() -> QdrantVectorStore:
    """Return a LangChain QdrantVectorStore bound to the shared collection."""
    return QdrantVectorStore(
        client=get_client(),
        collection_name=COLLECTION_NAME,
        embedding=_NoOpEmbeddings(),
    )


def ensure_collection():
    client = get_client()
    existing = {c.name for c in client.get_collections().collections}
    if COLLECTION_NAME in existing:
        # Verify stored dim matches; recreate if not (e.g. after model switch)
        info = client.get_collection(COLLECTION_NAME)
        stored_dim = info.config.params.vectors.size
        if stored_dim != VECTOR_SIZE:
            client.delete_collection(COLLECTION_NAME)
            existing.discard(COLLECTION_NAME)
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def store_vectors(doc_id: str, chunks: List[dict], embeddings: List[List[float]]) -> int:
    """
    Upsert chunk vectors into Qdrant using the raw client.
    Payload uses QdrantVectorStore's expected schema:
      page_content — the chunk text (read by similarity_search_with_score_by_vector)
      metadata     — chunk_id, doc_id, chunk_index
    """
    ensure_collection()
    client = get_client()

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "page_content": chunk["text"],
                "metadata": {
                    "chunk_id": chunk["id"],
                    "doc_id": doc_id,
                    "chunk_index": chunk.get("index", i),
                },
            },
        )
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


def get_collection_info() -> dict:
    try:
        ensure_collection()
        info = get_client().get_collection(COLLECTION_NAME)
        count = info.points_count or info.vectors_count or 0
        return {
            "collection": COLLECTION_NAME,
            "vectors_count": count,
            "status": str(info.status),
        }
    except Exception:
        return {"collection": COLLECTION_NAME, "vectors_count": 0, "status": "empty"}


def search_vectors(query_embedding: List[float], top_k: int = 5) -> List[dict]:
    """Cosine similarity search using raw qdrant-client for reliable payload handling."""
    ensure_collection()
    response = get_client().query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k,
        with_payload=True,
    )
    results = response.points
    out = []
    for r in results:
        payload = r.payload or {}
        # Support both new schema (page_content + metadata) and legacy schema (text top-level)
        text = payload.get("page_content") or payload.get("text", "")
        meta = payload.get("metadata", {})
        chunk_id = meta.get("chunk_id") or payload.get("chunk_id", "")
        doc_id = meta.get("doc_id") or payload.get("doc_id", "")
        out.append({
            "chunk_id": chunk_id,
            "text": text,
            "doc_id": doc_id,
            "score": round(float(r.score), 4),
            "retrieval_method": "vector",
        })
    return out


def clear_collection():
    """Delete and recreate the collection — wipes all vectors for a fresh session."""
    client = get_client()
    existing = {c.name for c in client.get_collections().collections}
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )


def scroll_all_chunks() -> List[dict]:
    """Return all stored chunks (for BM25 over the full corpus)."""
    ensure_collection()
    points, _ = get_client().scroll(
        collection_name=COLLECTION_NAME,
        limit=2000,
        with_payload=True,
        with_vectors=False,
    )
    out = []
    for p in points:
        payload = p.payload or {}
        # Support both new schema (page_content + metadata) and legacy schema (text top-level)
        text = payload.get("page_content") or payload.get("text", "")
        meta = payload.get("metadata", {})
        chunk_id = meta.get("chunk_id") or payload.get("chunk_id", "")
        doc_id = meta.get("doc_id") or payload.get("doc_id", "")
        if text:  # skip malformed points
            out.append({"chunk_id": chunk_id, "text": text, "doc_id": doc_id})
    return out
