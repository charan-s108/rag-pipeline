import os
import uuid
from typing import List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

COLLECTION_NAME = "rag_pipeline"
VECTOR_SIZE = 3072
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

_client: Optional[QdrantClient] = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL)
    return _client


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
    """Upsert chunk vectors into Qdrant."""
    ensure_collection()
    client = get_client()

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "chunk_id": chunk["id"],
                "text": chunk["text"],
                "doc_id": doc_id,
                "chunk_index": chunk["index"],
            },
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


def get_collection_info() -> dict:
    try:
        ensure_collection()
        info = get_client().get_collection(COLLECTION_NAME)
        # points_count is reliable; vectors_count can be None in newer Qdrant builds
        count = info.points_count or info.vectors_count or 0
        return {
            "collection": COLLECTION_NAME,
            "vectors_count": count,
            "status": str(info.status),
        }
    except Exception:
        return {"collection": COLLECTION_NAME, "vectors_count": 0, "status": "empty"}


def search_vectors(query_embedding: List[float], top_k: int = 5) -> List[dict]:
    """Cosine similarity search in Qdrant."""
    ensure_collection()
    results = get_client().search(
        collection_name=COLLECTION_NAME,
        query_vector=query_embedding,
        limit=top_k,
        with_payload=True,
    )
    return [
        {
            "chunk_id": r.payload["chunk_id"],
            "text": r.payload["text"],
            "doc_id": r.payload["doc_id"],
            "score": round(float(r.score), 4),
            "retrieval_method": "vector",
        }
        for r in results
    ]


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
    return [
        {
            "chunk_id": p.payload["chunk_id"],
            "text": p.payload["text"],
            "doc_id": p.payload["doc_id"],
        }
        for p in points
    ]
