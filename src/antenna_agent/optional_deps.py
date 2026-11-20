"""Lazy optional-dependency helpers (framework / RAG extras)."""

from __future__ import annotations


class OptionalDependencyError(RuntimeError):
    """Raised when an optional extra is required but not installed."""


def require_langgraph():
    try:
        import langgraph  # noqa: F401
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:  # pragma: no cover - exercised when extra missing
        raise OptionalDependencyError(
            "LangGraph is required for the workflow command. "
            "Install with: pip install 'antenna-agent[workflow]' "
            "or use the project .venv-agent environment."
        ) from exc
    return START, END, StateGraph


def require_sqlite_checkpointer():
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:  # pragma: no cover
        raise OptionalDependencyError(
            "langgraph-checkpoint-sqlite is required for agent persistence. "
            "Install with: pip install 'antenna-agent[workflow]'."
        ) from exc
    return SqliteSaver


def require_langchain_documents():
    try:
        from langchain_core.documents import Document
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError as exc:  # pragma: no cover
        raise OptionalDependencyError(
            "LangChain document/splitter components are required for RAG. "
            "Install with: pip install 'antenna-agent[rag]' "
            "or use the project .venv-agent environment."
        ) from exc
    return Document, RecursiveCharacterTextSplitter


def require_chromadb():
    try:
        import chromadb
        from chromadb.config import Settings
    except ImportError as exc:  # pragma: no cover
        raise OptionalDependencyError(
            "ChromaDB is required for vector indexing. "
            "Install with: pip install 'antenna-agent[rag]'."
        ) from exc
    return chromadb, Settings


def require_sentence_transformers():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover
        raise OptionalDependencyError(
            "sentence-transformers is required for local embeddings. "
            "Install with: pip install 'antenna-agent[rag]'."
        ) from exc
    return SentenceTransformer


def require_pypdf():
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise OptionalDependencyError(
            "pypdf is required for PDF parsing. "
            "Install with: pip install 'antenna-agent[rag]'."
        ) from exc
    return PdfReader
