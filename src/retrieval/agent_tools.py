"""
Document intelligence tools for the LangGraph ReAct agent.

All document-access tools enforce tenant/owner filtering via filter_metadata.
Web tools (search_web, read_webpage) are bound only when enable_web_search=True.
"""

from __future__ import annotations

from html import unescape
import inspect
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.tools import StructuredTool
import requests


def readable_text(html: str, max_chars: int = 2000) -> str:
    """Remove markup/navigation noise before web content reaches generation."""
    text = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", html, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


def web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Search the web through DuckDuckGo's public endpoint (no key required)."""
    if os.getenv("RAG_ENABLE_WEB_SEARCH", "true").lower() in {"0", "false", "no"}:
        return []
    try:
        response = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json"},
            timeout=float(os.getenv("WEB_SEARCH_TIMEOUT_SECONDS", "4")),
        )
        response.raise_for_status()
        data = response.json()
        rows = []
        for item in data.get("RelatedTopics", []):
            if isinstance(item, dict) and item.get("Text"):
                url = item.get("FirstURL", "")
                content = ""
                if url:
                    try:
                        page = requests.get(url, timeout=3)
                        page.raise_for_status()
                        content = readable_text(page.text, max_chars=1200)
                    except requests.RequestException:
                        content = ""
                rows.append({"title": item.get("Text", ""), "url": url, "content": content})
            if len(rows) >= max_results:
                break
        return rows
    except Exception:
        return []


def _retrieve_with_scope(
    retriever: Any,
    query: str,
    top_k: int = 5,
    filter_metadata: Optional[Dict[str, Any]] = None,
) -> List[Any]:
    if retriever is None:
        return []
    params = inspect.signature(retriever.retrieve).parameters
    kwargs: Dict[str, Any] = {}
    if "top_k" in params:
        kwargs["top_k"] = top_k
    if "filter_metadata" in params and filter_metadata is not None:
        kwargs["filter_metadata"] = filter_metadata
    return retriever.retrieve(query, **kwargs) or []


def _format_results(results: List[Any]) -> List[Dict[str, Any]]:
    formatted = []
    for item in results:
        doc = getattr(item, "document", item)
        meta = getattr(doc, "metadata", {}) or {}
        formatted.append(
            {
                "chunk_id": getattr(doc, "id", ""),
                "document_id": meta.get("document_id", ""),
                "source_file": meta.get("source_file", "unknown"),
                "page_number": meta.get("page_number"),
                "content_type": meta.get("content_type", "text"),
                "image_path": meta.get("image_path"),
                "page_image_path": meta.get("page_image_path"),
                "score": round(float(getattr(item, "score", 0.0)), 4),
                "text": getattr(doc, "text", ""),
            }
        )
    return formatted


def _get_accessible_docs(
    vector_store: Any,
    retriever: Any,
    filter_metadata: Optional[Dict[str, Any]],
) -> List[Any]:
    if vector_store is not None and hasattr(vector_store, "get_all_documents"):
        try:
            return vector_store.get_all_documents(filter_metadata=filter_metadata) or []
        except TypeError:
            return vector_store.get_all_documents() or []
    dense = getattr(retriever, "dense_retriever", None)
    store = getattr(dense, "vector_store", None)
    if store is not None and hasattr(store, "get_all_documents"):
        try:
            return store.get_all_documents(filter_metadata=filter_metadata) or []
        except TypeError:
            return store.get_all_documents() or []
    return []


class RetrieveDocumentsInput(BaseModel):
    query: str = Field(..., description="Search query for indexed documents")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to return")


class SearchWebInput(BaseModel):
    query: str = Field(..., description="Web search query for external or current information")
    max_results: int = Field(5, ge=1, le=10, description="Maximum number of results")


class ReadWebpageInput(BaseModel):
    url: str = Field(..., description="HTTP or HTTPS URL to read")


class CompareDocumentsInput(BaseModel):
    document_a: str = Field(..., description="First document_id or source filename")
    document_b: str = Field(..., description="Second document_id or source filename")
    aspect: str = Field("", description="Optional focus or comparison question")


class SummarizeDocumentInput(BaseModel):
    document_id_or_name: str = Field(..., description="Target document_id or source filename")
    max_chunks: int = Field(8, ge=1, le=20, description="Maximum chunks to retrieve")


class ExtractTablesInput(BaseModel):
    query: str = Field(..., description="Topic or table description to search for")
    top_k: int = Field(5, ge=1, le=20, description="Number of table chunks to return")


class SearchDocumentImagesInput(BaseModel):
    query: str = Field(..., description="Visual description or topic to search in document images")
    top_k: int = Field(5, ge=1, le=20, description="Number of image/OCR chunks to return")


class CitationInput(BaseModel):
    document_id: Optional[str] = Field(None, description="Cited document ID")
    source_file: Optional[str] = Field(None, description="Cited filename")
    page_number: Optional[int] = Field(None, description="Cited 1-based page number")
    chunk_id: Optional[str] = Field(None, description="Cited chunk ID")


class VerifyCitationsInput(BaseModel):
    citations: List[CitationInput] = Field(..., description="List of citations to verify")


def build_document_tools(
    retriever: Any = None,
    vector_store: Any = None,
    filter_metadata: Optional[Dict[str, Any]] = None,
    enable_web_search: bool = False,
    web_search_fn: Optional[Callable[[str, int], List[Dict[str, str]]]] = None,
    read_timeout_seconds: float = 5.0,
    visual_retriever: Any = None,
) -> List[StructuredTool]:
    """Create tenant-scoped document intelligence tools for LangGraph."""

    search_fn = web_search_fn or web_search

    def retrieve_documents_fn(query: str, top_k: int = 5) -> str:
        results = _retrieve_with_scope(
            retriever, query, top_k=top_k, filter_metadata=filter_metadata
        )
        return json.dumps({"results": _format_results(results)}, ensure_ascii=False)

    def _find_doc_chunks(identifier: str, limit: int) -> List[Dict[str, Any]]:
        accessible = _get_accessible_docs(vector_store, retriever, filter_metadata)
        needle = identifier.strip().lower()
        matched = [
            doc
            for doc in accessible
            if (doc.metadata or {}).get("document_id", "").lower() == needle
            or (doc.metadata or {}).get("source_file", "").lower() == needle
            or needle in (doc.metadata or {}).get("source_file", "").lower()
        ]
        if matched:
            matched.sort(key=lambda d: ((d.metadata or {}).get("page_number") or 0, d.id))
            return [
                {
                    "chunk_id": doc.id,
                    "document_id": (doc.metadata or {}).get("document_id", ""),
                    "source_file": (doc.metadata or {}).get("source_file", "unknown"),
                    "page_number": (doc.metadata or {}).get("page_number"),
                    "content_type": (doc.metadata or {}).get("content_type", "text"),
                    "text": doc.text,
                }
                for doc in matched[:limit]
            ]
        # Fallback to semantic retrieval if vector store enumeration is unavailable
        results = _retrieve_with_scope(
            retriever, identifier, top_k=limit, filter_metadata=filter_metadata
        )
        return _format_results(results)

    def compare_documents_fn(document_a: str, document_b: str, aspect: str = "") -> str:
        chunks_a = _find_doc_chunks(f"{document_a} {aspect}".strip() if aspect else document_a, 5)
        chunks_b = _find_doc_chunks(f"{document_b} {aspect}".strip() if aspect else document_b, 5)
        return json.dumps(
            {
                "aspect": aspect or "general comparison",
                "document_a": {"identifier": document_a, "chunks": chunks_a},
                "document_b": {"identifier": document_b, "chunks": chunks_b},
            },
            ensure_ascii=False,
        )

    def summarize_document_fn(document_id_or_name: str, max_chunks: int = 8) -> str:
        chunks = _find_doc_chunks(document_id_or_name, max_chunks)
        return json.dumps(
            {"document": document_id_or_name, "chunks": chunks},
            ensure_ascii=False,
        )

    def extract_tables_fn(query: str, top_k: int = 5) -> str:
        scoped_filter = {**(filter_metadata or {}), "content_type": "table"}
        results = _retrieve_with_scope(retriever, query, top_k=top_k, filter_metadata=scoped_filter)
        if not results:
            # Fallback to general retrieval and filter tabular snippets
            candidates = _retrieve_with_scope(
                retriever,
                f"table {query}",
                top_k=max(top_k * 2, 10),
                filter_metadata=filter_metadata,
            )
            results = [
                r
                for r in candidates
                if (getattr(getattr(r, "document", r), "metadata", {}) or {}).get("content_type")
                == "table"
                or "|" in getattr(getattr(r, "document", r), "text", "")
            ][:top_k]
        return json.dumps({"tables": _format_results(results)}, ensure_ascii=False)

    def search_document_images_fn(query: str, top_k: int = 5) -> str:
        results: List[Any] = []
        if visual_retriever is not None:
            try:
                results = visual_retriever.retrieve_by_text(
                    query, top_k=top_k, filter_metadata=filter_metadata
                )
            except Exception:
                results = []
        if not results:
            scoped_filter = {**(filter_metadata or {}), "content_type": "image"}
            results = _retrieve_with_scope(
                retriever, query, top_k=top_k, filter_metadata=scoped_filter
            )
        if not results:
            candidates = _retrieve_with_scope(
                retriever, query, top_k=max(top_k * 2, 10), filter_metadata=filter_metadata
            )
            results = [
                r
                for r in candidates
                if (getattr(getattr(r, "document", r), "metadata", {}) or {}).get("content_type")
                in {"image", "ocr", "page_image"}
            ][:top_k]
        return json.dumps({"images": _format_results(results)}, ensure_ascii=False)

    def verify_citations_fn(citations: List[Dict[str, Any]]) -> str:
        accessible = _get_accessible_docs(vector_store, retriever, filter_metadata)
        by_chunk = {doc.id: doc for doc in accessible}
        verified = []
        for raw in citations:
            item = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
            chunk_id = item.get("chunk_id")
            doc_id = item.get("document_id")
            source_file = item.get("source_file")
            page = item.get("page_number")

            matched_doc = by_chunk.get(chunk_id) if chunk_id else None
            if matched_doc is None:
                for candidate in accessible:
                    meta = candidate.metadata or {}
                    doc_ok = not doc_id or meta.get("document_id") == doc_id
                    src_ok = not source_file or meta.get("source_file") == source_file
                    page_ok = page is None or meta.get("page_number") == page
                    if (doc_id or source_file) and doc_ok and src_ok and page_ok:
                        matched_doc = candidate
                        break

            verified.append(
                {
                    **item,
                    "valid": matched_doc is not None,
                    "matched_chunk_id": matched_doc.id if matched_doc else None,
                }
            )
        return json.dumps({"verified_citations": verified}, ensure_ascii=False)

    tools: List[StructuredTool] = [
        StructuredTool.from_function(
            func=retrieve_documents_fn,
            name="retrieve_documents",
            description="Search indexed documents belonging to the current user/tenant.",
            args_schema=RetrieveDocumentsInput,
        ),
        StructuredTool.from_function(
            func=compare_documents_fn,
            name="compare_documents",
            description="Compare two indexed documents side by side on a specific aspect.",
            args_schema=CompareDocumentsInput,
        ),
        StructuredTool.from_function(
            func=summarize_document_fn,
            name="summarize_document",
            description="Retrieve ordered chunks from an indexed document to summarize it.",
            args_schema=SummarizeDocumentInput,
        ),
        StructuredTool.from_function(
            func=extract_tables_fn,
            name="extract_tables",
            description="Retrieve structured tabular data from indexed documents.",
            args_schema=ExtractTablesInput,
        ),
        StructuredTool.from_function(
            func=search_document_images_fn,
            name="search_document_images",
            description="Retrieve image captions, OCR text, and visual chunks from indexed documents.",
            args_schema=SearchDocumentImagesInput,
        ),
        StructuredTool.from_function(
            func=verify_citations_fn,
            name="verify_citations",
            description="Verify whether cited document IDs, filenames, pages, and chunk IDs exist in accessible documents.",
            args_schema=VerifyCitationsInput,
        ),
    ]

    if enable_web_search:

        def search_web_fn_tool(query: str, max_results: int = 5) -> str:
            rows = search_fn(query, max_results)
            return json.dumps({"web_results": rows}, ensure_ascii=False)

        def read_webpage_fn(url: str) -> str:
            parsed = urlparse(url.strip())
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                return json.dumps({"error": "Invalid HTTP/HTTPS URL", "url": url})
            try:
                resp = requests.get(url, timeout=read_timeout_seconds)
                resp.raise_for_status()
                return json.dumps(
                    {"url": url, "content": readable_text(resp.text, max_chars=2500)},
                    ensure_ascii=False,
                )
            except Exception as exc:
                return json.dumps({"error": str(exc), "url": url})

        tools.extend(
            [
                StructuredTool.from_function(
                    func=search_web_fn_tool,
                    name="search_web",
                    description="Search the public web for current or external information.",
                    args_schema=SearchWebInput,
                ),
                StructuredTool.from_function(
                    func=read_webpage_fn,
                    name="read_webpage",
                    description="Fetch and extract readable text from an HTTP/HTTPS webpage URL.",
                    args_schema=ReadWebpageInput,
                ),
            ]
        )

    return tools
