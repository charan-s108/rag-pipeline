"""
LangChain-compatible document loader wrapping the RAG pipeline's ingest logic.

RAGFileLoader exposes the existing 3-strategy PDF fallback chain
(pymupdf4llm → PyMuPDF → pytesseract) through the standard BaseLoader
interface so it can be used as a drop-in LangChain component.
"""
from typing import Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from .ingest import parse_file


class RAGFileLoader(BaseLoader):
    """
    Loads a single file (PDF, TXT, CSV) using the pipeline's parse_file()
    and yields one LangChain Document containing the extracted text.

    Usage:
        loader = RAGFileLoader(filename="report.pdf", content=raw_bytes)
        docs = loader.load()           # List[Document]
        # or
        for doc in loader.lazy_load(): # streaming
            ...
    """

    def __init__(self, filename: str, content: bytes):
        self.filename = filename
        self.content = content

    def lazy_load(self) -> Iterator[Document]:
        result = parse_file(self.filename, self.content)
        yield Document(
            page_content=result["text"],
            metadata={
                "filename": self.filename,
                "file_type": result.get("file_type", ""),
                "char_count": result.get("char_count", 0),
                "lines": result.get("lines", 0),
                "extraction_strategy": result.get("extraction_strategy", ""),
            },
        )
