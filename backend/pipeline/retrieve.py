import hashlib
from typing import List

from rank_bm25 import BM25Okapi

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
    # Build a lookup: chunk_id → raw vector score
    vector_score_map = {r["chunk_id"]: round(r["score"], 4) for r in vector_results}
    max_vector_score = max(vector_score_map.values(), default=0.0)

    # 3. Sparse BM25 retrieval over full corpus
    bm25_results = _bm25_search(query, top_k=top_k * 2)

    # 4. Fuse rankings
    fused = _rrf_fusion(vector_results, bm25_results, top_k=top_k)

    # 5. Attach vector_score to each fused chunk for optional reranking
    for chunk in fused:
        chunk["vector_score"] = vector_score_map.get(chunk["chunk_id"], 0.0)

    # 6. Optional deduplication — remove chunks with identical content fingerprints
    dedup_removed = 0
    if deduplicate:
        fused, dedup_removed = _deduplicate(fused)

    return {
        "results": fused,
        "max_vector_score": round(max_vector_score, 4),
        "is_relevant": max_vector_score >= 0.40,
        "query_embedding_preview": query_embedding[:32],
        "query_embedding_dims": len(query_embedding),
        "dedup_removed": dedup_removed,
    }


def _deduplicate(chunks: List[dict]) -> tuple[List[dict], int]:
    """Remove chunks with identical text fingerprints, keeping highest-scored copy."""
    seen: dict[str, dict] = {}
    for chunk in chunks:
        fp = hashlib.md5(chunk["text"][:200].encode()).hexdigest()
        if fp not in seen or chunk["score"] > seen[fp]["score"]:
            seen[fp] = chunk
    unique = list(seen.values())
    # Restore original score ordering
    unique.sort(key=lambda c: c["score"], reverse=True)
    return unique, len(chunks) - len(unique)


def _bm25_search(query: str, top_k: int = 10) -> List[dict]:
    chunks = scroll_all_chunks()
    if not chunks:
        return []
    tokenized = [c["text"].lower().split() for c in chunks]
    if not any(tokenized):
        return []

    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.lower().split())

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {
            "chunk_id": chunks[i]["chunk_id"],
            "text": chunks[i]["text"],
            "doc_id": chunks[i]["doc_id"],
            "score": round(float(s), 4),
            "retrieval_method": "bm25",
        }
        for i, s in ranked
        if s > 0
    ]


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
