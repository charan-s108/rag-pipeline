import os
from typing import List

from google import genai
from google.genai import types


def _get_model() -> str:
    return os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")


def _client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in environment")
    return genai.Client(api_key=api_key)


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Embed a list of document chunks. Model is read from EMBEDDING_MODEL env var."""
    client = _client()
    result = client.models.embed_content(
        model=_get_model(),
        contents=texts,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    return [list(e.values) for e in result.embeddings]


def get_query_embedding(query: str) -> List[float]:
    """Embed a search query (RETRIEVAL_QUERY task type for better recall)."""
    client = _client()
    result = client.models.embed_content(
        model=_get_model(),
        contents=[query],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return list(result.embeddings[0].values)


def list_embedding_models() -> List[dict]:
    """Return all models that support the embedContent action."""
    client = _client()
    models = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", []) or []
        if "embedContent" in str(actions):
            models.append({"name": m.name, "display_name": getattr(m, "display_name", "")})
    return models
