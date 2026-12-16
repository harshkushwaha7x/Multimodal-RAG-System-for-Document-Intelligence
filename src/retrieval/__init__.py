"""Retrieval modules for vector search and RAG."""

from .vector_db import (
    VectorStore,
    PostgresVectorStore,
    FAISSVectorStore,
    Document,
    SearchResult,
    create_vector_store,
)
from .hybrid_search import HybridRetriever, DenseRetriever, SparseRetriever
from .rag_pipeline import RAGPipeline, RAGResponse
from .reranker import CrossEncoderReranker, get_reranker
from .agent_tools import build_document_tools
from .agentic_workflow import AgenticRAGWorkflow, WorkflowState, web_search
from .citation_verifier import (
    ABSTENTION_MESSAGE,
    CitationVerificationReport,
    CitationVerifier,
    StructuredCitation,
)
from .memory import ConversationManager, ConversationRecord, get_conversation_manager
from .visual_retriever import MultimodalHybridRetriever, VisualRetriever

__all__ = [
    "VectorStore",
    "PostgresVectorStore",
    "FAISSVectorStore",
    "Document",
    "SearchResult",
    "create_vector_store",
    "HybridRetriever",
    "DenseRetriever",
    "SparseRetriever",
    "RAGPipeline",
    "RAGResponse",
    "CrossEncoderReranker",
    "get_reranker",
    "AgenticRAGWorkflow",
    "WorkflowState",
    "web_search",
    "build_document_tools",
    "ABSTENTION_MESSAGE",
    "StructuredCitation",
    "CitationVerificationReport",
    "CitationVerifier",
    "ConversationManager",
    "ConversationRecord",
    "get_conversation_manager",
    "VisualRetriever",
    "MultimodalHybridRetriever",
]
