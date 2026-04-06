import os
import time
from typing import List

from google import genai
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def _get_model() -> str:
    return os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")


def _api_key() -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY is not set in environment")
    return key


_EMBED_BATCH_SIZE = 20   # texts per API call
_EMBED_BATCH_DELAY = 2.0  # seconds between batches (free tier: 1500 RPM)


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of document chunks (RETRIEVAL_DOCUMENT task type).

    Batches requests to avoid hitting the free-tier rate limit on large PDFs.
    Sends _EMBED_BATCH_SIZE texts per call with a short delay between batches.
    """
    embedder = GoogleGenerativeAIEmbeddings(
        model=_get_model(),
        google_api_key=_api_key(),
        task_type="RETRIEVAL_DOCUMENT",
    )

    all_embeddings: List[List[float]] = []
    for i in range(0, len(texts), _EMBED_BATCH_SIZE):
        batch = texts[i : i + _EMBED_BATCH_SIZE]
        all_embeddings.extend(embedder.embed_documents(batch))
        # Pause between batches (skip after the last batch)
        if i + _EMBED_BATCH_SIZE < len(texts):
            time.sleep(_EMBED_BATCH_DELAY)

    return all_embeddings


def get_query_embedding(query: str) -> List[float]:
    """Embed a search query (RETRIEVAL_QUERY task type for better recall)."""
    embedder = GoogleGenerativeAIEmbeddings(
        model=_get_model(),
        google_api_key=_api_key(),
        task_type="RETRIEVAL_QUERY",
    )
    return embedder.embed_query(query)


def list_embedding_models() -> List[dict]:
    """Return all models that support the embedContent action."""
    client = genai.Client(api_key=_api_key())
    models = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", []) or []
        if "embedContent" in str(actions):
            models.append({"name": m.name, "display_name": getattr(m, "display_name", "")})
    return models
