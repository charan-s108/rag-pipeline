import hashlib
from typing import List

from langchain_community.retrievers import BM25Retriever

from .embed import get_query_embedding
from .store import search_vectors, scroll_all_chunks


def retrieve(query: str, top_k: int = 5, deduplicate: bool = False) -> dict:
    """
    Hybrid retrieval: dense vector search (Qdrant) + sparse BM25 keyword search,
    fused with Reciprocal Rank Fusion (RRF).

    deduplicate — when True, removes chunks whose text content is identical
                  (same first-200-char fingerprint) before returning results.
    """
    # 1. Encode query
    query_embedding = get_query_embedding(query)

    # 2. Dense retrieval — preserve raw cosine scores per chunk + global max
    vector_results = search_vectors(query_embedding, top_k=top_k * 2)
    vector_score_map = {r["chunk_id"]: round(r["score"], 4) for r in vector_results}
    max_vector_score = max(vector_score_map.values(), default=0.0)

    # 3. Sparse BM25 retrieval via LangChain BM25Retriever
    bm25_results = _bm25_search(query, top_k=top_k * 2)

    # 4. Fuse rankings with RRF — fetch extra buffer so dedup still leaves top_k results
    fused = _rrf_fusion(vector_results, bm25_results, top_k=top_k + 5)

    # 5. Attach raw vector_score to each fused chunk for optional reranking
    for chunk in fused:
        chunk["vector_score"] = vector_score_map.get(chunk["chunk_id"], 0.0)

    # 6. Optional deduplication — then slice back to top_k
    dedup_removed = 0
    if deduplicate:
        fused, dedup_removed = _deduplicate(fused)

    fused = fused[:top_k]

    return {
        "results": fused,
        "max_vector_score": round(max_vector_score, 4),
        "is_relevant": max_vector_score >= 0.40,
        "query_embedding_preview": query_embedding[:32],
        "query_embedding_dims": len(query_embedding),
        "dedup_removed": dedup_removed,
    }


def _bm25_search(query: str, top_k: int = 10) -> List[dict]:
    """Sparse keyword retrieval using LangChain BM25Retriever."""
    chunks = scroll_all_chunks()
    if not chunks:
        return []

    retriever = BM25Retriever.from_texts(
        texts=[c["text"] for c in chunks],
        metadatas=[{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"]} for c in chunks],
        k=top_k,
    )
    docs = retriever.invoke(query)

    return [
        {
            "chunk_id": doc.metadata["chunk_id"],
            "text": doc.page_content,
            "doc_id": doc.metadata["doc_id"],
            "score": 1.0,  # BM25Retriever ranks by relevance; raw score not exposed
            "retrieval_method": "bm25",
        }
        for doc in docs
    ]


def _deduplicate(chunks: List[dict]) -> tuple[List[dict], int]:
    """Remove chunks with identical text fingerprints, keeping highest-scored copy."""
    seen: dict[str, dict] = {}
    for chunk in chunks:
        fp = hashlib.md5(chunk["text"][:200].encode()).hexdigest()
        if fp not in seen or chunk["score"] > seen[fp]["score"]:
            seen[fp] = chunk
    unique = list(seen.values())
    unique.sort(key=lambda c: c["score"], reverse=True)
    return unique, len(chunks) - len(unique)


def _rrf_fusion(
    vector_results: List[dict],
    bm25_results: List[dict],
    top_k: int = 5,
    k: int = 60,
) -> List[dict]:
    scores: dict[str, float] = {}
    chunk_map: dict[str, dict] = {}

    for rank, item in enumerate(vector_results):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        chunk_map[cid] = item

    for rank, item in enumerate(bm25_results):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        if cid not in chunk_map:
            chunk_map[cid] = item

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {**chunk_map[cid], "score": round(score, 4), "retrieval_method": "hybrid"}
        for cid, score in ranked
    ]
