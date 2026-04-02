// ============================================================
// helpers.js — Utility functions for the RAG Pipeline
// ============================================================

/**
 * Generate a random alphanumeric ID
 */
export const generateId = () => Math.random().toString(36).substr(2, 9);

/**
 * Get current timestamp in HH:MM:SS format
 */
export const getTimestamp = () => {
  const now = new Date();
  return `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}:${String(now.getSeconds()).padStart(2, "0")}`;
};

/**
 * Split text into chunks with configurable size and overlap
 */
export const chunkText = (text, chunkSize, overlap) => {
  const chunks = [];
  let start = 0;
  while (start < text.length) {
    const end = Math.min(start + chunkSize, text.length);
    chunks.push(text.slice(start, end));
    start += chunkSize - overlap;
    if (start >= text.length) break;
  }
  return chunks;
};

/**
 * Generate a fake embedding vector of given dimensions
 * Values range from -1.0 to 1.0
 */
export const generateFakeEmbedding = (dims = 384) => {
  const emb = [];
  for (let i = 0; i < dims; i++) {
    emb.push(parseFloat((Math.random() * 2 - 1).toFixed(4)));
  }
  return emb;
};

/**
 * Compute cosine similarity between two vectors
 */
export const cosineSimilarity = (a, b) => {
  let dot = 0, magA = 0, magB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    magA += a[i] * a[i];
    magB += b[i] * b[i];
  }
  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
};

/**
 * Compute keyword-based relevance score between a query and chunk text.
 * Uses TF-based scoring so retrieval results actually match the user's
 * query instead of returning random cosine results from fake embeddings.
 *
 * @param {string} query - User's search query
 * @param {string} text - The text content of a chunk
 * @returns {number} Relevance score between 0.0 and 1.0
 */
export const keywordRelevance = (query, text) => {
  const queryTerms = query
    .toLowerCase()
    .replace(/[?.,!;:'"]/g, "")
    .split(/\s+/)
    .filter((t) => t.length > 2);

  if (queryTerms.length === 0) return Math.random() * 0.1;

  const chunkLower = text.toLowerCase();
  const chunkWords = chunkLower.split(/\s+/);
  const totalChunkWords = chunkWords.length || 1;

  let matchedTerms = 0;
  let totalHits = 0;

  for (const term of queryTerms) {
    const regex = new RegExp(term, "gi");
    const matches = chunkLower.match(regex);
    if (matches && matches.length > 0) {
      matchedTerms++;
      totalHits += matches.length;
    }
  }

  const termCoverage = matchedTerms / queryTerms.length;
  const hitDensity = Math.min(totalHits / totalChunkWords, 1.0);

  const raw = termCoverage * 0.6 + hitDensity * 0.4;
  const noise = Math.random() * 0.05;

  return Math.min(parseFloat((raw + noise).toFixed(4)), 1.0);
};

/**
 * Build a grounded response from retrieved chunks and query.
 * Scans each chunk for sentences relevant to the query,
 * stitches them together with citation markers [1], [2], etc.
 */
export const buildGroundedResponse = (query, retrievedChunks) => {
  const queryTerms = query
    .toLowerCase()
    .replace(/[?.,!;:'"]/g, "")
    .split(/\s+/)
    .filter((t) => t.length > 2);

  const citedIndices = [];
  const responseParts = [];

  retrievedChunks.forEach((chunk, idx) => {
    const sentences = chunk.text
      .replace(/\n+/g, ". ")
      .split(/[.!?]+/)
      .map((s) => s.trim())
      .filter((s) => s.length > 15);

    const scoredSentences = sentences.map((s) => {
      const sLower = s.toLowerCase();
      let hits = 0;
      for (const term of queryTerms) {
        if (sLower.includes(term)) hits++;
      }
      return { text: s, hits };
    });

    const relevant = scoredSentences
      .filter((s) => s.hits > 0)
      .sort((a, b) => b.hits - a.hits)
      .slice(0, 2);

    if (relevant.length > 0) {
      citedIndices.push(idx);
      const citation = `[${idx + 1}]`;
      relevant.forEach((s) => {
        let text = s.text;
        if (!text.endsWith(".")) text += ".";
        text = text.charAt(0).toUpperCase() + text.slice(1);
        responseParts.push(`${text} ${citation}`);
      });
    }
  });

  if (responseParts.length === 0) {
    const fallback = retrievedChunks[0]?.text?.slice(0, 200) || "No relevant information found.";
    return {
      response: `Based on the retrieved documents: ${fallback}... [1]`,
      citedIndices: [0],
    };
  }

  const intro = `Based on the retrieved documents, here is what was found regarding "${query}":\n\n`;
  const body = responseParts.join(" ");

  return { response: intro + body, citedIndices };
};

/**
 * Async delay helper
 */
export const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
