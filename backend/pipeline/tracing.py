"""
LangSmith tracing configuration for the RAG pipeline.

Call configure_tracing() once at FastAPI startup. It reads environment
variables set in .env and either enables or silently disables tracing.

To enable LangSmith tracing, add to your .env:
    LANGCHAIN_TRACING_V2=true
    LANGCHAIN_API_KEY=ls__your_key_here
    LANGCHAIN_PROJECT=rag-pipeline

With tracing enabled, every LangChain / LangGraph call is automatically
captured in your LangSmith dashboard — no code changes needed beyond this.
"""
import os


def configure_tracing() -> None:
    """
    Enable LangSmith tracing if LANGCHAIN_API_KEY is set in the environment.
    Otherwise disable it silently to suppress warnings.
    """
    if os.getenv("LANGCHAIN_API_KEY"):
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_PROJECT", "rag-pipeline")
    else:
        # Disable explicitly to prevent LangChain from emitting tracing warnings
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
