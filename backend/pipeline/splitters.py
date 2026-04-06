"""
LangChain-compatible text splitters wrapping the RAG pipeline's chunking logic.

RAGTextSplitter exposes all 5 custom chunking strategies through the standard
TextSplitter interface so they can be used as drop-in LangChain components.

Strategies: fixed_boundary | recursive | sentence | structure_aware | semantic
"""
from typing import List

from langchain_text_splitters import TextSplitter

from .chunk import chunk_text


class RAGTextSplitter(TextSplitter):
    """
    Wraps chunk.py's chunk_text() dispatcher as a LangChain TextSplitter.

    All 5 custom strategies are available — fixed_boundary (default),
    recursive, sentence, structure_aware, and semantic.

    Usage:
        splitter = RAGTextSplitter(strategy="semantic", chunk_size=256, overlap=50)
        chunks = splitter.split_text(text)          # List[str]
        docs   = splitter.create_documents([text])  # List[Document]
    """

    def __init__(
        self,
        strategy: str = "fixed_boundary",
        chunk_size: int = 256,
        overlap: int = 50,
        add_quality_scores: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.add_quality_scores = add_quality_scores
        # Store raw chunks (with metadata) for callers that need quality scores
        self._last_chunks: List[dict] = []

    def split_text(self, text: str) -> List[str]:
        """Split text and return plain strings (standard TextSplitter interface)."""
        self._last_chunks = chunk_text(
            text=text,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
            strategy=self.strategy,
            add_quality_scores=self.add_quality_scores,
        )
        return [c["text"] for c in self._last_chunks]

    def split_text_with_metadata(self, text: str) -> List[dict]:
        """Split text and return full chunk dicts including id, index, quality, etc."""
        self.split_text(text)
        return self._last_chunks
