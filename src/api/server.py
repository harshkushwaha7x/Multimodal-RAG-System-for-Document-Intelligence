"""
FastAPI Server for Multimodal RAG System.
Provides REST API endpoints for document processing and Q&A.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, Header
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import tempfile
from pathlib import Path
import time
import os
import hashlib
from collections import deque

# Add parent to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.preprocessing import PDFParser, TextChunker, CVPipeline, make_chunk_id, validate_upload
from src.preprocessing.pdf_parser import ImageExtractor, OCRProcessor
from src.embeddings import CustomEmbedder
from src.retrieval import FAISSVectorStore, Document, HybridRetriever, RAGPipeline, DenseRetriever, SparseRetriever
from src.utils import get_logger, get_config
from src.api.auth import require_auth, get_rate_limiter
from src.api.cache import get_cache

logger = get_logger(__name__)
config = get_config()
_bearer = HTTPBearer(auto_error=False)


async def auth_dependency(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    x_api_key: Optional[str] = Header(default=None),
):
    user = require_auth(credentials, x_api_key)
    if not get_rate_limiter().is_allowed(user.user_id):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    return user


async def admin_dependency(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    x_api_key: Optional[str] = Header(default=None),
):
    user = require_auth(credentials, x_api_key)
    if not get_rate_limiter().is_allowed(user.user_id):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    if os.getenv("AUTH_ENABLED", "false").lower() in {"1", "true", "yes"} and user.role != "admin":
        raise HTTPException(status_code=403, detail="Administrator role required")
    return user

# FastAPI app
app = FastAPI(
    title="Multimodal RAG API",
    description="REST API for document intelligence and Q&A",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:7860").split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
vector_store: Optional[FAISSVectorStore] = None
rag_pipeline: Optional[RAGPipeline] = None
embedder: Optional[CustomEmbedder] = None
_latencies = deque(maxlen=1000)


def _safe_index_path(value: str) -> Path:
    """Restrict persisted indexes to the repository artifacts directory."""
    root = (Path.cwd() / "artifacts").resolve()
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    candidate = candidate.resolve()
    if candidate != root and root not in candidate.parents:
        raise HTTPException(status_code=400, detail="Index path must be inside artifacts/")
    return candidate


def _extract_upload_text(path: Path, filename: str) -> list:
    """Extract searchable text from PDFs and standalone images with provenance."""
    chunk_sources = []
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        result = CVPipeline().process_image(path)
        if result.text:
            chunk_sources.append((result.text, {"page_number": 1, "content_type": "ocr_image"}))
        return chunk_sources

    parser = PDFParser(extract_tables=True)
    parsed = parser.parse(path)
    weak_pages = [page.page_number for page in parsed.pages if len(page.text.strip()) < 20]
    ocr_pages = {}
    if weak_pages:
        ocr_pages = {
            row["page"]: row["text"]
            for row in OCRProcessor().ocr_pdf(path, pages=weak_pages)
            if row.get("text")
        }
    for page in parsed.pages:
        native_text = page.text.strip()
        page_text = native_text if len(native_text) >= 20 else (ocr_pages.get(page.page_number, "") or native_text)
        if page_text:
            chunk_sources.append((page_text, {"page_number": page.page_number, "content_type": "text" if len(native_text) >= 20 else "ocr"}))
        for table_index, table in enumerate(page.tables, 1):
            table_text = parser.table_extractor.table_to_text(table)
            if table_text:
                chunk_sources.append((table_text, {"page_number": page.page_number, "content_type": "table", "table_id": table_index}))
    try:
        image_extractor = ImageExtractor(
            output_dir=Path("artifacts") / "images" / path.stem,
            generate_captions=True,
        )
        for image in image_extractor.extract_images(path):
            image_text = image_extractor.image_to_text(image)
            if image_text:
                chunk_sources.append((image_text, {"page_number": image["page"], "content_type": "image", "image_path": image["path"]}))
    except Exception as exc:
        logger.warning(f"Embedded image extraction skipped for {filename}: {exc}")
    return chunk_sources


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in bounded chunks and stop before exceeding the limit."""
    chunks = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured size limit")
        chunks.append(chunk)
    return b"".join(chunks)


# Request/Response models
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="The question to ask")
    top_k: int = Field(5, ge=1, le=20, description="Number of sources to retrieve")
    model: str = Field("qwen2", description="LLM model to use")


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    latency_ms: float
    trace_id: Optional[str] = None


class AgenticQueryResponse(BaseModel):
    question: str
    route: str
    answer: str
    web_results: List[dict] = []


class IngestRequest(BaseModel):
    index_path: str = Field("artifacts/index", description="Path to save/load index")


class StatusResponse(BaseModel):
    status: str
    documents_count: int
    model_name: Optional[str]


class HealthResponse(BaseModel):
    status: str
    version: str


class MetricsResponse(BaseModel):
    requests: int
    p50_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float


# Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="healthy", version="1.0.0")


@app.get("/ready", response_model=HealthResponse)
async def readiness_check():
    """Readiness requires an initialized pipeline and vector store."""
    if rag_pipeline is None or vector_store is None:
        raise HTTPException(status_code=503, detail="RAG system is not initialized")
    return HealthResponse(status="ready", version="1.0.0")


@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    values = sorted(_latencies)
    percentile = lambda p: values[min(len(values) - 1, int(len(values) * p / 100))] if values else 0.0
    return MetricsResponse(requests=len(values), p50_latency_ms=percentile(50), p95_latency_ms=percentile(95), max_latency_ms=max(values) if values else 0.0)


@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get system status."""
    global vector_store, rag_pipeline
    
    return StatusResponse(
        status="ready" if rag_pipeline else "not_initialized",
        documents_count=vector_store.count if vector_store else 0,
        model_name=rag_pipeline.model_name if rag_pipeline else None
    )


@app.post("/initialize", dependencies=[Depends(admin_dependency)])
async def initialize(model: str = "qwen2"):
    """Initialize the RAG system."""
    global vector_store, rag_pipeline, embedder
    
    try:
        embedder = CustomEmbedder()
        vector_store = FAISSVectorStore(embedding_dim=embedder.embedding_dim)
        
        # Use DenseRetriever wrapper and SparseRetriever
        dense_retriever = DenseRetriever(vector_store=vector_store, embedder=embedder)
        sparse_retriever = SparseRetriever()
        
        retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever
        )
        
        rag_pipeline = RAGPipeline(
            retriever=retriever,
            model_name=model,
            enable_reranking=config.retrieval.enable_reranking,
            candidate_k=config.retrieval.candidate_k,
            enable_query_expansion=config.retrieval.enable_query_expansion,
            enable_hyde=config.retrieval.enable_hyde,
        )
        
        return {"status": "success", "message": f"Initialized with model: {model}"}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Initialization error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/upload", dependencies=[Depends(auth_dependency)])
async def ingest_upload(files: List[UploadFile] = File(...)):
    """Upload and process documents."""
    global vector_store, embedder, rag_pipeline
    
    # Auto-initialize if needed
    if vector_store is None or embedder is None:
        embedder = CustomEmbedder()
        vector_store = FAISSVectorStore(embedding_dim=embedder.embedding_dim)
    
    try:
        chunker = TextChunker(chunk_size=512, chunk_overlap=50)
        all_chunks = []
        processed_files = []
        
        allowed_extensions = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        for file in files:
            suffix = Path(file.filename or "upload.pdf").suffix.lower() or ".pdf"
            if suffix not in allowed_extensions:
                raise HTTPException(status_code=415, detail="Unsupported file extension")
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp_path = Path(tmp.name)
                    max_bytes = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25")) * 1024 * 1024
                    content = await _read_upload_limited(file, max_bytes)
                    try:
                        validate_upload(tmp_path, content, max_bytes)
                    except ValueError as exc:
                        status = 413 if "size" in str(exc) else 415
                        raise HTTPException(status_code=status, detail=str(exc)) from exc
                    if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                        try:
                            from PIL import Image
                            import io
                            with Image.open(io.BytesIO(content)) as image:
                                image.verify()
                        except Exception as exc:
                            raise HTTPException(status_code=415, detail="Invalid image content") from exc
                    tmp.write(content)
                document_id = hashlib.sha256(content).hexdigest()[:16]
                for extracted_text, metadata in _extract_upload_text(tmp_path, file.filename or tmp_path.name):
                    chunks = chunker.chunk(extracted_text)
                    for chunk_index, chunk in enumerate(chunks):
                        chunk.metadata.update(metadata)
                        chunk.metadata["source_file"] = file.filename
                        chunk.metadata["document_id"] = document_id
                        chunk.chunk_id = make_chunk_id(
                            document_id,
                            metadata.get("page_number", 0),
                            metadata.get("content_type", "text"),
                            chunk_index,
                            chunk.text,
                        )
                        all_chunks.append(chunk)
                processed_files.append(file.filename)
            finally:
                if tmp_path and tmp_path.exists():
                    tmp_path.unlink()
        
        if not all_chunks:
            raise HTTPException(status_code=400, detail="No text extracted")
        
        # Generate embeddings
        texts = [c.text for c in all_chunks]
        embeddings = embedder.encode(texts, show_progress=True)
        
        # Create documents
        documents = [
            Document(
                id=c.chunk_id,
                text=c.text,
                embedding=embeddings[i],
                metadata=c.metadata
            )
            for i, c in enumerate(all_chunks)
        ]
        existing_document_ids = {
            doc.metadata.get("document_id")
            for doc in vector_store.get_all_documents()
        }
        documents = [
            doc for doc in documents
            if doc.metadata.get("document_id") not in existing_document_ids
        ]
        if not documents:
            return {"status": "already_indexed", "chunks_created": 0, "files_processed": processed_files}
        
        vector_store.add_documents(documents)
        get_cache().invalidate_all()
        
        # Auto-initialize RAG pipeline
        dense_retriever = DenseRetriever(vector_store=vector_store, embedder=embedder)
        sparse_retriever = SparseRetriever()
        # Re-index the complete collection so FAISS and BM25 stay synchronized.
        sparse_retriever.index_documents(vector_store.get_all_documents())
        
        retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever
        )
        
        rag_pipeline = RAGPipeline(
            retriever=retriever,
            model_name="qwen2",
            enable_reranking=config.retrieval.enable_reranking,
            candidate_k=config.retrieval.candidate_k,
            enable_query_expansion=config.retrieval.enable_query_expansion,
            enable_hyde=config.retrieval.enable_hyde,
        )
        
        return {
            "status": "success",
            "chunks_created": len(documents),
            "files_processed": processed_files
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/load", dependencies=[Depends(admin_dependency)])
async def ingest_load(request: IngestRequest):
    """Load existing index from disk."""
    global vector_store, rag_pipeline, embedder
    
    try:
        path = _safe_index_path(request.index_path)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Index not found: {path}")
        
        embedder = CustomEmbedder()
        vector_store = FAISSVectorStore(embedding_dim=embedder.embedding_dim)
        vector_store.load(str(path))
        get_cache().invalidate_all()
        
        # Use correct retriever setup
        dense_retriever = DenseRetriever(vector_store=vector_store, embedder=embedder)
        
        docs = vector_store.get_all_documents()
        sparse_retriever = SparseRetriever()
        sparse_retriever.index_documents(docs)
        
        retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever
        )
        
        rag_pipeline = RAGPipeline(
            retriever=retriever,
            model_name="qwen2",
            enable_reranking=config.retrieval.enable_reranking,
            candidate_k=config.retrieval.candidate_k,
            enable_query_expansion=config.retrieval.enable_query_expansion,
            enable_hyde=config.retrieval.enable_hyde,
        )
        
        return {
            "status": "success",
            "documents_count": vector_store.count,
            "index_path": str(path)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Load error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(auth_dependency)])
async def query(request: QueryRequest):
    """Query the RAG system."""
    global rag_pipeline
    
    if rag_pipeline is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        import time
        start = time.time()
        
        response = rag_pipeline.query(request.question, top_k=request.top_k)
        
        latency = (time.time() - start) * 1000
        _latencies.append(latency)
        
        # Use citations (correct attribute) instead of sources
        sources = []
        for citation in response.citations[:5]:
            sources.append({
                "text": citation.text_snippet[:200] if citation.text_snippet else "",
                "score": citation.relevance_score,
                "source_file": citation.source_file,
                "page": citation.page
            })
        
        return QueryResponse(
            answer=response.answer,
            sources=sources,
            latency_ms=latency
        )
        
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/agentic", response_model=AgenticQueryResponse, dependencies=[Depends(auth_dependency)])
async def agentic_query(request: QueryRequest):
    """Route a question through the LangGraph document/web workflow."""
    if rag_pipeline is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    try:
        state = rag_pipeline.query_agentic(request.question)
        return AgenticQueryResponse(question=request.question, route=state.get("route", "documents"),
                                    answer=state.get("answer", ""), web_results=state.get("web_results", []))
    except Exception as exc:
        logger.error(f"Agentic query error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/documents", dependencies=[Depends(admin_dependency)])
async def clear_documents():
    """Clear all documents from the index."""
    global vector_store, embedder, rag_pipeline
    
    if vector_store is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    # Reinitialize empty store
    vector_store = FAISSVectorStore(embedding_dim=embedder.embedding_dim)
    rag_pipeline = None
    get_cache().invalidate_all()
    
    return {"status": "success", "message": "All documents cleared"}


@app.post("/save", dependencies=[Depends(admin_dependency)])
async def save_index(path: str = "artifacts/index"):
    """Save the current index to disk."""
    global vector_store
    
    if vector_store is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        safe_path = _safe_index_path(path)
        vector_store.save(str(safe_path))
        return {"status": "success", "path": str(safe_path)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
