"""
LangChain SSE callback handler for the RAG pipeline.

SSECallbackHandler pushes stage-start, stage-end, and token events into an
asyncio.Queue so a FastAPI StreamingResponse can emit them as SSE events.

This is backward-compatible — existing endpoints are unchanged. Attach this
handler to any LangChain Runnable via the `callbacks` parameter to gain
per-stage SSE visibility on existing individual endpoints.

Usage:
    queue = asyncio.Queue()
    handler = SSECallbackHandler(queue)

    async def event_stream():
        asyncio.create_task(producer(handler))
        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\\n\\n"
        yield "data: [DONE]\\n\\n"
"""
import asyncio
from typing import Any, Dict, List, Optional, Union

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


class SSECallbackHandler(BaseCallbackHandler):
    """
    Emits RAG pipeline events into an asyncio.Queue for SSE consumption.

    Event shapes emitted:
        {"type": "stage", "stage": "<name>", "status": "start"}
        {"type": "stage", "stage": "<name>", "status": "end", "count": N}
        {"type": "token", "token": "<text>"}
        {"type": "llm_end"}
    """

    def __init__(self, queue: asyncio.Queue):
        super().__init__()
        self._q = queue

    # ── Retriever events ──────────────────────────────────────────────────────

    def on_retriever_start(
        self, serialized: Dict[str, Any], query: str, **kwargs: Any
    ) -> None:
        self._q.put_nowait({"type": "stage", "stage": "retrieve", "status": "start", "query": query})

    def on_retriever_end(self, documents: List[Any], **kwargs: Any) -> None:
        self._q.put_nowait({"type": "stage", "stage": "retrieve", "status": "end", "count": len(documents)})

    def on_retriever_error(self, error: Union[Exception, KeyboardInterrupt], **kwargs: Any) -> None:
        self._q.put_nowait({"type": "stage", "stage": "retrieve", "status": "error", "error": str(error)})

    # ── LLM / Chat model events ───────────────────────────────────────────────

    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> None:
        self._q.put_nowait({"type": "stage", "stage": "generate", "status": "start"})

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        if token:
            self._q.put_nowait({"type": "token", "token": token})

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self._q.put_nowait({"type": "llm_end"})

    def on_llm_error(self, error: Union[Exception, KeyboardInterrupt], **kwargs: Any) -> None:
        self._q.put_nowait({"type": "stage", "stage": "generate", "status": "error", "error": str(error)})

    # ── Chain events (generic — used by LangGraph nodes) ──────────────────────

    def on_chain_start(
        self, serialized: Dict[str, Any], inputs: Dict[str, Any], **kwargs: Any
    ) -> None:
        name = (serialized or {}).get("name", "unknown")
        self._q.put_nowait({"type": "stage", "stage": name, "status": "start"})

    def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> None:
        pass  # LangGraph node end events are handled via astream_events in main.py

    def on_chain_error(self, error: Union[Exception, KeyboardInterrupt], **kwargs: Any) -> None:
        self._q.put_nowait({"type": "error", "error": str(error)})
