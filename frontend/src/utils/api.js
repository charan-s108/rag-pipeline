// ============================================================
// api.js — HTTP client for the FastAPI backend
// ============================================================

const BASE = "/api";

async function _post(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `${res.status} ${res.statusText}`);
  }
  return res.json();
}

async function _get(path) {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `${res.status} ${res.statusText}`);
  }
  return res.json();
}

/** Upload a File object */
export async function uploadFile(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${BASE}/upload`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text() || `Upload failed: ${res.status}`);
  return res.json();
}

/** Analyse document and return recommended chunking strategy + scores */
export async function recommendStrategy(text) {
  return _post("/chunk/recommend", { text });
}

/** Chunk text; returns { chunks, count, strategy, latency_ms } */
export async function chunkDocument(docId, text, chunkSize, overlap, strategy = "fixed_boundary", includeQuality = false) {
  return _post("/chunk", {
    doc_id: docId, text, chunk_size: chunkSize, overlap,
    strategy, include_quality: includeQuality,
  });
}

/** Embed chunks; returns { embeddings_preview, full_embeddings, dims, latency_ms } */
export async function embedChunks(docId, chunks) {
  return _post("/embed", { doc_id: docId, chunks });
}

/** Store chunk vectors in Qdrant; returns { vectors_stored, latency_ms } */
export async function storeVectors(docId, chunks, embeddings) {
  return _post("/store", { doc_id: docId, chunks, embeddings });
}

/** HyDE query transformation; returns { original, hypothetical, method, latency_ms } */
export async function transformQuery(query) {
  return _post("/transform", { query });
}

/** Hybrid retrieval; returns { results, max_vector_score, dedup_removed, latency_ms } */
export async function retrieveChunks(query, topK = 5, deduplicate = false, transformedQuery = null) {
  return _post("/retrieve", {
    query,
    top_k: topK,
    deduplicate,
    use_transformed_query: transformedQuery,
  });
}

/** Rerank chunks; returns { chunks, method, latency_ms } */
export async function rerankChunks(query, chunks, method = "vector_score") {
  return _post("/rerank", { query, chunks, method });
}

/** Grounded generation; returns { response, citations, confidence, latency_ms } */
export async function generateAnswer(query, chunks, maxVectorScore = 1.0) {
  return _post("/generate", { query, chunks, max_vector_score: maxVectorScore });
}

/**
 * Streaming generation — calls onToken(text) for each streamed token.
 * Returns a promise that resolves when streaming is complete.
 */
export async function generateAnswerStream(query, chunks, maxVectorScore = 1.0, onToken) {
  const res = await fetch(`${BASE}/generate/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, chunks, max_vector_score: maxVectorScore }),
  });
  if (!res.ok) throw new Error(await res.text() || `Stream failed: ${res.status}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop(); // keep incomplete line
    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const data = line.slice(6).trim();
      if (data === "[DONE]") return;
      let parsed;
      try {
        parsed = JSON.parse(data);
      } catch (_) {
        continue; // skip malformed SSE frames
      }
      if (parsed.error) throw new Error(parsed.error);
      if (parsed.token) onToken(parsed.token);
    }
  }
}

/** LLM-as-a-Judge evaluation; returns { answer_relevance, context_relevance, groundedness, eval_score } */
export async function evaluateResponse(query, response, chunks) {
  return _post("/evaluate", { query, response, chunks });
}

/** Dashboard stats */
export async function getStats() {
  return _get("/stats");
}

/** Clear all Qdrant vectors and reset session */
export async function resetSession() {
  return _post("/reset", {});
}
