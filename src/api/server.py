"""
FastAPI Server for Multimodal RAG System.
Provides REST API endpoints for document processing and Q&A.
"""

from contextlib import asynccontextmanager
from fastapi import APIRouter, FastAPI, HTTPException, UploadFile, File, Depends, Header
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
import inspect
import json
import asyncio
from pathlib import Path
import os
import hashlib
from collections import deque

# Add parent to path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.preprocessing import (
    StructureAwareChunker,
    extract_document_sources,
    extract_visual_assets,
    make_chunk_id,
    validate_upload,
)
from src.embeddings import CustomEmbedder
from src.retrieval import (
    FAISSVectorStore,
    VectorStore,
    VisualRetriever,
    Document,
    HybridRetriever,
    RAGPipeline,
    DenseRetriever,
    SparseRetriever,
    create_vector_store,
    get_conversation_manager,
)
from src.utils import get_logger, get_config
from src.api.auth import User, authentication_required, require_auth, get_rate_limiter
from src.api.cache import get_cache
from src.api.jobs import get_job_manager
from src.mlops.langsmith_tracing import trace_run
import uuid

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
    if authentication_required() and user.role != "admin":
        raise HTTPException(status_code=403, detail="Administrator role required")
    return user


# Global state
vector_store: Optional[VectorStore] = None
visual_retriever: Optional[VisualRetriever] = None
rag_pipeline: Optional[RAGPipeline] = None
embedder: Optional[CustomEmbedder] = None
_latencies = deque(maxlen=1000)
_metrics_counters: Dict[str, int] = {
    "errors": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
}


def _default_model_name() -> str:
    return os.getenv("LLM_MODEL", "qwen2")


def _resolve_user(user: Optional[User]) -> User:
    """Resolve authenticated user for both FastAPI DI and direct unit-test calls."""
    if isinstance(user, User):
        return user
    return require_auth()


def _tenant_filter(user: User) -> Dict[str, str]:
    """Return strict ownership + tenant filter metadata for a user."""
    return {
        "owner_id": user.user_id,
        "tenant_id": user.tenant_id or user.user_id,
    }


def _build_pipeline(
    store: VectorStore,
    emb: CustomEmbedder,
    model_name: Optional[str] = None,
    provider_name: Optional[str] = None,
) -> RAGPipeline:
    """Build synchronized dense + sparse hybrid retriever and RAG pipeline."""
    dense_retriever = DenseRetriever(vector_store=store, embedder=emb)
    sparse_retriever = SparseRetriever()
    all_docs = store.get_all_documents()
    if all_docs:
        sparse_retriever.index_documents(all_docs)

    retriever = HybridRetriever(dense_retriever=dense_retriever, sparse_retriever=sparse_retriever)
    return RAGPipeline(
        retriever=retriever,
        model_name=model_name or _default_model_name(),
        provider_name=provider_name,
        enable_reranking=config.retrieval.enable_reranking,
        candidate_k=config.retrieval.candidate_k,
        enable_query_expansion=config.retrieval.enable_query_expansion,
        enable_hyde=config.retrieval.enable_hyde,
        visual_retriever=visual_retriever,
    )


def _ensure_backend_initialized(model_name: Optional[str] = None) -> None:
    """Initialize embedder, configured vector store, and pipeline if missing."""
    global vector_store, rag_pipeline, embedder

    if embedder is None:
        embedder = CustomEmbedder()
    if vector_store is None:
        vector_store = create_vector_store(embedding_dim=embedder.embedding_dim)
        if hasattr(vector_store, "initialize"):
            vector_store.initialize()
    if rag_pipeline is None:
        rag_pipeline = _build_pipeline(vector_store, embedder, model_name=model_name)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Attach persistent vector store on startup when configured and reachable."""
    if os.getenv("AUTO_INIT_ON_STARTUP", "true").lower() in {"1", "true", "yes"}:
        try:
            if (
                os.getenv("VECTOR_STORE_BACKEND", "").lower() == "postgres"
                or config.database.effective_backend == "postgres"
            ):
                _ensure_backend_initialized()
        except Exception as exc:
            logger.warning(f"Startup vector store attachment deferred: {exc}")
    yield
    if vector_store is not None and hasattr(vector_store, "close"):
        try:
            vector_store.close()
        except Exception:
            pass


# FastAPI app
app = FastAPI(
    title="Multimodal RAG API",
    description="REST API for document intelligence and Q&A",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:7860").split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter()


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


def _extract_visual_sources(path: Path, filename: str, document_id: str) -> list:
    return extract_visual_assets(
        path,
        filename,
        document_id,
        render_pages=config.visual.render_pdf_pages,
        dpi=config.visual.page_dpi,
    )


def _extract_upload_text(path: Path, filename: str) -> list:
    return extract_document_sources(path, filename)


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
            raise HTTPException(
                status_code=413, detail="Uploaded file exceeds the configured size limit"
            )
        chunks.append(chunk)
    return b"".join(chunks)


# Request/Response models
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="The question to ask")
    top_k: int = Field(5, ge=1, le=20, description="Number of sources to retrieve")


class AgenticQueryRequest(QueryRequest):
    use_web_search: bool = Field(False, description="Explicitly enable external web search")
    thread_id: Optional[str] = Field(None, description="Optional conversation thread ID")


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    latency_ms: float
    trace_id: Optional[str] = None
    model: Optional[str] = None
    provider: Optional[str] = None
    usage: Optional[dict] = None


class AgenticQueryResponse(BaseModel):
    question: str
    route: str
    answer: str
    web_results: List[dict] = []
    thread_id: Optional[str] = None
    tool_calls: List[dict] = []
    sources: List[dict] = []
    model: Optional[str] = None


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
    errors: int = 0
    p50_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


# Endpoints
@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="healthy", version="1.0.0")


@router.get("/ready", response_model=HealthResponse)
async def readiness_check():
    """Readiness requires an initialized pipeline and vector store."""
    if rag_pipeline is None or vector_store is None:
        raise HTTPException(status_code=503, detail="RAG system is not initialized")
    return HealthResponse(status="ready", version="1.0.0")


@router.get("/metrics", response_model=MetricsResponse)
async def metrics():
    values = sorted(_latencies)

    def percentile(p):
        return values[min(len(values) - 1, int(len(values) * p / 100))] if values else 0.0

    return MetricsResponse(
        requests=len(values),
        errors=_metrics_counters["errors"],
        p50_latency_ms=percentile(50),
        p95_latency_ms=percentile(95),
        max_latency_ms=max(values) if values else 0.0,
        total_tokens=_metrics_counters["total_tokens"],
        prompt_tokens=_metrics_counters["prompt_tokens"],
        completion_tokens=_metrics_counters["completion_tokens"],
    )


@router.get("/status", response_model=StatusResponse)
async def get_status():
    """Get system status."""
    global vector_store, rag_pipeline

    return StatusResponse(
        status="ready" if rag_pipeline else "not_initialized",
        documents_count=vector_store.count if vector_store else 0,
        model_name=rag_pipeline.model_name if rag_pipeline else None,
    )


@router.post("/initialize", dependencies=[Depends(admin_dependency)])
async def initialize(model: Optional[str] = None, provider: Optional[str] = None):
    """Initialize the RAG system with the configured persistent vector store."""
    global vector_store, rag_pipeline, embedder

    selected_model = model or _default_model_name()
    try:
        embedder = CustomEmbedder()
        vector_store = create_vector_store(embedding_dim=embedder.embedding_dim)
        if hasattr(vector_store, "initialize"):
            vector_store.initialize()

        rag_pipeline = _build_pipeline(
            vector_store, embedder, model_name=selected_model, provider_name=provider
        )

        return {
            "status": "success",
            "message": f"Initialized with model: {rag_pipeline.model_name}",
            "backend": type(vector_store).__name__,
            "provider": (
                rag_pipeline.llm_provider.provider_name if rag_pipeline.llm_provider else "local"
            ),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Initialization error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _validate_and_prepare_upload(filename: str, content: bytes, max_bytes: int) -> tuple:
    """Validate uploaded bytes and return (filename, suffix, content, document_id)."""
    allowed_extensions = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    suffix = Path(filename or "upload.pdf").suffix.lower() or ".pdf"
    if suffix not in allowed_extensions:
        raise HTTPException(status_code=415, detail="Unsupported file extension")

    try:
        validate_upload(Path(filename or f"upload{suffix}"), content, max_bytes)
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

    document_id = hashlib.sha256(content).hexdigest()[:16]
    return filename or f"upload{suffix}", suffix, content, document_id


def _index_prepared_uploads(prepared: List[tuple], owner_scope: Dict[str, str]) -> Dict:
    """Persist uploaded objects, extract text/visual chunks, and index them."""
    global vector_store, visual_retriever, embedder, rag_pipeline

    _ensure_backend_initialized()
    job_mgr = get_job_manager()

    chunker = StructureAwareChunker(chunk_size=512, chunk_overlap=50)
    all_chunks = []
    all_visual_assets = []
    processed_files = []
    skipped_existing = False
    existing_document_ids = {
        doc.metadata.get("document_id")
        for doc in vector_store.get_all_documents(filter_metadata=owner_scope)
    }

    for filename, _suffix, content, document_id in prepared:
        processed_files.append(filename)
        if document_id in existing_document_ids:
            skipped_existing = True
            continue

        stored_path = job_mgr.storage.save(
            owner_scope["tenant_id"], owner_scope["owner_id"], document_id, filename, content
        )

        visual_assets = []
        page_visuals = {}
        try:
            visual_assets = _extract_visual_sources(stored_path, filename, document_id)
            all_visual_assets.extend(visual_assets)
            for asset in visual_assets:
                pnum = asset.get("page_number")
                if pnum is not None and (
                    pnum not in page_visuals or asset.get("content_type") == "page_image"
                ):
                    page_visuals[pnum] = asset.get("page_image_path") or asset.get("image_path")
        except Exception as exc:
            logger.warning(f"Visual asset extraction skipped: {exc}")

        extracted_sources = _extract_upload_text(stored_path, filename)
        if not extracted_sources and visual_assets:
            extracted_sources = [
                (
                    asset.get("text") or f"Visual asset {filename}",
                    {
                        "page_number": asset.get("page_number", 1),
                        "content_type": asset.get("content_type", "image"),
                        "image_path": asset.get("image_path"),
                    },
                )
                for asset in visual_assets[:1]
            ]

        for extracted_text, metadata in extracted_sources:
            enriched_meta = {
                **metadata,
                "source_file": filename,
                "document_id": document_id,
                "stored_object_path": str(stored_path),
                **owner_scope,
            }
            if metadata.get("page_number") in page_visuals:
                enriched_meta.setdefault("page_image_path", page_visuals[metadata["page_number"]])
            chunks = chunker.chunk(extracted_text, metadata=enriched_meta)
            for chunk_index, chunk in enumerate(chunks):
                for key, value in enriched_meta.items():
                    chunk.metadata.setdefault(key, value)
                chunk.metadata["source_file"] = filename
                chunk.metadata["document_id"] = document_id
                chunk.metadata.update(owner_scope)
                raw_chunk_id = make_chunk_id(
                    document_id,
                    chunk.metadata.get("page_number", 0),
                    chunk.metadata.get("content_type", "text"),
                    chunk_index,
                    chunk.text,
                )
                chunk.chunk_id = (
                    f"{owner_scope['tenant_id']}:{owner_scope['owner_id']}:{raw_chunk_id}"
                )
                all_chunks.append(chunk)

    if not all_chunks:
        if skipped_existing and processed_files:
            return {
                "status": "already_indexed",
                "chunks_created": 0,
                "visual_assets_indexed": 0,
                "files_processed": processed_files,
            }
        raise ValueError("No text extracted")

    texts = [c.text for c in all_chunks]
    embeddings = embedder.encode(texts, show_progress=True)
    documents = [
        Document(id=c.chunk_id, text=c.text, embedding=embeddings[i], metadata=c.metadata)
        for i, c in enumerate(all_chunks)
    ]
    vector_store.add_documents(documents)

    visual_indexed = 0
    if all_visual_assets and config.visual.enable_visual_retrieval:
        try:
            if visual_retriever is None:
                visual_retriever = VisualRetriever(
                    vector_store=create_vector_store(
                        embedding_dim=config.visual.embedding_dim,
                        table_name="visual_embeddings",
                    )
                )
            visual_indexed = len(
                visual_retriever.index_visual_assets(all_visual_assets, owner_scope=owner_scope)
            )
        except Exception as exc:
            logger.warning(f"Visual indexing skipped: {exc}")

    get_cache().invalidate_all()
    current_model = rag_pipeline.model_name if rag_pipeline else _default_model_name()
    rag_pipeline = _build_pipeline(vector_store, embedder, model_name=current_model)

    return {
        "status": "success",
        "chunks_created": len(documents),
        "visual_assets_indexed": visual_indexed,
        "files_processed": processed_files,
    }


@router.post("/ingest/upload")
async def ingest_upload(
    files: List[UploadFile] = File(...),
    user: User = Depends(auth_dependency),
):
    """Upload and process documents synchronously with durable storage and tenant isolation."""
    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    max_bytes = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25")) * 1024 * 1024

    try:
        prepared = []
        for file in files:
            content = await _read_upload_limited(file, max_bytes)
            prepared.append(
                _validate_and_prepare_upload(file.filename or "upload.pdf", content, max_bytes)
            )
        return await asyncio.to_thread(_index_prepared_uploads, prepared, owner_scope)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/upload/async", status_code=202)
async def ingest_upload_async(
    files: List[UploadFile] = File(...),
    user: User = Depends(auth_dependency),
):
    """Queue document ingestion in the background and return a trackable job ID."""
    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    max_bytes = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25")) * 1024 * 1024

    prepared = []
    for file in files:
        content = await _read_upload_limited(file, max_bytes)
        prepared.append(
            _validate_and_prepare_upload(file.filename or "upload.pdf", content, max_bytes)
        )

    filenames = [item[0] for item in prepared]
    job = get_job_manager().submit(
        owner_id=resolved_user.user_id,
        tenant_id=owner_scope["tenant_id"],
        files=filenames,
        worker_fn=lambda: _index_prepared_uploads(prepared, owner_scope),
    )
    return job.to_dict()


@router.get("/ingest/jobs")
async def list_ingestion_jobs(user: User = Depends(auth_dependency)):
    """List background ingestion jobs owned by the authenticated user."""
    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    jobs = get_job_manager().list_jobs(resolved_user.user_id, owner_scope["tenant_id"])
    return {"jobs": [j.to_dict() for j in jobs]}


@router.get("/ingest/jobs/{job_id}")
async def get_ingestion_job(job_id: str, user: User = Depends(auth_dependency)):
    """Get status for a specific background ingestion job owned by the user."""
    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    try:
        job = get_job_manager().get_job(job_id, resolved_user.user_id, owner_scope["tenant_id"])
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if job is None:
        raise HTTPException(status_code=404, detail="Ingestion job not found")
    return job.to_dict()


@router.post("/ingest/load", dependencies=[Depends(admin_dependency)])
async def ingest_load(request: IngestRequest):
    """Load existing FAISS index from disk into the active vector store."""
    global vector_store, rag_pipeline, embedder

    try:
        path = _safe_index_path(request.index_path)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Index not found: {path}")

        embedder = CustomEmbedder()
        target_store = create_vector_store(embedding_dim=embedder.embedding_dim)
        if isinstance(target_store, FAISSVectorStore):
            target_store.load(str(path))
            vector_store = target_store
        else:
            faiss_loader = FAISSVectorStore(embedding_dim=embedder.embedding_dim)
            faiss_loader.load(str(path))
            if hasattr(target_store, "initialize"):
                target_store.initialize()
            loaded_docs = faiss_loader.get_all_documents()
            if loaded_docs:
                missing_embeddings = [d for d in loaded_docs if d.embedding is None]
                if missing_embeddings:
                    vecs = embedder.encode([d.text for d in missing_embeddings])
                    for doc, vec in zip(missing_embeddings, vecs):
                        doc.embedding = vec
                target_store.add_documents(loaded_docs)
            vector_store = target_store

        get_cache().invalidate_all()
        rag_pipeline = _build_pipeline(vector_store, embedder)

        return {"status": "success", "documents_count": vector_store.count, "index_path": str(path)}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Load error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents")
async def list_documents(user: User = Depends(auth_dependency)):
    """List documents owned by the authenticated user."""
    if vector_store is None:
        return {"documents": []}

    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    docs = vector_store.get_all_documents(filter_metadata=owner_scope)

    summary: Dict[str, dict] = {}
    for doc in docs:
        doc_id = doc.metadata.get("document_id") or doc.id
        entry = summary.setdefault(
            doc_id,
            {
                "document_id": doc_id,
                "source_file": doc.metadata.get("source_file", "unknown"),
                "chunks": 0,
            },
        )
        entry["chunks"] += 1
    return {"documents": list(summary.values())}


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str, user: User = Depends(auth_dependency)):
    """Delete a specific document owned by the authenticated user."""
    global rag_pipeline

    if vector_store is None:
        raise HTTPException(status_code=400, detail="System not initialized")

    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    deleted = vector_store.delete_by_filter({"document_id": document_id, **owner_scope})
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found")

    get_cache().invalidate_all()
    if embedder is not None:
        current_model = rag_pipeline.model_name if rag_pipeline else _default_model_name()
        rag_pipeline = _build_pipeline(vector_store, embedder, model_name=current_model)
    return {"status": "success", "chunks_deleted": deleted, "document_id": document_id}


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, user: User = Depends(auth_dependency)):
    """Query the RAG system scoped to the authenticated user's documents."""
    global rag_pipeline

    if rag_pipeline is None:
        raise HTTPException(status_code=400, detail="System not initialized")

    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)

    try:
        import time

        trace_id = str(uuid.uuid4())
        trace_meta = {"tenant_id": owner_scope["tenant_id"], "user_id": resolved_user.user_id}
        start = time.time()

        with trace_run("api.query", metadata=trace_meta):
            query_params = inspect.signature(rag_pipeline.query).parameters
            if "filter_metadata" in query_params:
                response = await asyncio.to_thread(
                    rag_pipeline.query,
                    request.question,
                    top_k=request.top_k,
                    filter_metadata=owner_scope,
                )
            else:
                response = await asyncio.to_thread(
                    rag_pipeline.query, request.question, top_k=request.top_k
                )

        latency = (time.time() - start) * 1000
        _latencies.append(latency)
        usage = (response.metadata or {}).get("usage") or {}
        _metrics_counters["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        _metrics_counters["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        _metrics_counters["total_tokens"] += int(usage.get("total_tokens") or 0)

        # Use citations (correct attribute) instead of sources
        sources = []
        for citation in response.citations[:5]:
            sources.append(
                {
                    "text": citation.text_snippet[:200] if citation.text_snippet else "",
                    "score": citation.relevance_score,
                    "source_file": citation.source_file,
                    "page": citation.page,
                    "image_path": getattr(citation, "image_path", None),
                    "page_image_path": getattr(citation, "page_image_path", None),
                }
            )

        return QueryResponse(
            answer=response.answer,
            sources=sources,
            latency_ms=latency,
            trace_id=trace_id,
            model=(response.metadata or {}).get("model"),
            provider=(response.metadata or {}).get("provider"),
            usage=usage or None,
        )

    except Exception as e:
        _metrics_counters["errors"] += 1
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _format_sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


def _extract_agentic_sources(retrieved: list) -> List[dict]:
    sources = []
    for item in retrieved[:5]:
        if isinstance(item, dict):
            sources.append(
                {
                    "text": (item.get("text") or "")[:200],
                    "score": item.get("score", 0.0),
                    "source_file": item.get("source_file", "unknown"),
                    "page": item.get("page_number"),
                    "image_path": item.get("image_path"),
                    "page_image_path": item.get("page_image_path"),
                }
            )
        elif hasattr(item, "source_file"):
            sources.append(
                {
                    "text": (getattr(item, "text_snippet", "") or "")[:200],
                    "score": getattr(item, "relevance_score", 0.0),
                    "source_file": getattr(item, "source_file", "unknown"),
                    "page": getattr(item, "page", None),
                    "image_path": getattr(item, "image_path", None),
                    "page_image_path": getattr(item, "page_image_path", None),
                }
            )
    return sources


@router.post("/query/visual")
async def query_visual(request: QueryRequest, user: User = Depends(auth_dependency)):
    """Text-to-image visual retrieval across indexed figures and rendered PDF pages."""
    if visual_retriever is None:
        raise HTTPException(status_code=400, detail="Visual index not initialized")

    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)

    results = await asyncio.to_thread(
        visual_retriever.retrieve_by_text,
        request.question,
        top_k=request.top_k,
        filter_metadata=owner_scope,
    )
    return {
        "query": request.question,
        "results": [
            {
                "id": r.document.id,
                "score": r.score,
                "source_file": r.document.metadata.get("source_file"),
                "page": r.document.metadata.get("page_number"),
                "content_type": r.document.metadata.get("content_type"),
                "image_path": r.document.metadata.get("image_path"),
                "page_image_path": r.document.metadata.get("page_image_path"),
                "text": r.document.text,
            }
            for r in results
        ],
    }


@router.post("/query/visual/image")
async def query_by_image(
    file: UploadFile = File(...),
    top_k: int = 5,
    user: User = Depends(auth_dependency),
):
    """Image-to-image and image-to-text retrieval using an uploaded query image."""
    if visual_retriever is None:
        raise HTTPException(status_code=400, detail="Visual index not initialized")

    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    max_bytes = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25")) * 1024 * 1024
    content = await _read_upload_limited(file, max_bytes)

    try:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(content)) as img:
            query_img = img.convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=415, detail="Invalid query image") from exc

    text_retriever = getattr(rag_pipeline, "retriever", None)
    bundle = await asyncio.to_thread(
        visual_retriever.retrieve_text_for_image,
        query_img,
        text_retriever=text_retriever,
        top_k=top_k,
        filter_metadata=owner_scope,
    )
    return {
        "visual_matches": [
            {
                "id": r.document.id,
                "score": r.score,
                "source_file": r.document.metadata.get("source_file"),
                "page": r.document.metadata.get("page_number"),
                "image_path": r.document.metadata.get("image_path"),
                "text": r.document.text,
            }
            for r in bundle["visual_matches"]
        ],
        "text_matches": [
            {
                "id": r.document.id,
                "score": r.score,
                "source_file": r.document.metadata.get("source_file"),
                "page": r.document.metadata.get("page_number"),
                "text": r.document.text[:200],
            }
            for r in bundle["text_matches"]
        ],
    }


@router.post("/query/stream")
async def query_stream(request: QueryRequest, user: User = Depends(auth_dependency)):
    """Stream RAG answer tokens and retrieved sources over Server-Sent Events (SSE)."""
    if rag_pipeline is None:
        raise HTTPException(status_code=400, detail="System not initialized")

    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)

    async def event_generator():
        try:
            iterator = rag_pipeline.stream_query(
                request.question, top_k=request.top_k, filter_metadata=owner_scope
            )
            while True:
                item = await asyncio.to_thread(next, iterator, None)
                if item is None:
                    break
                event_type = item.get("type", "message")
                yield _format_sse(event_type, item)
        except Exception as exc:
            logger.error(f"Streaming query error: {exc}")
            yield _format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/query/agentic", response_model=AgenticQueryResponse)
async def agentic_query(
    request: AgenticQueryRequest,
    user: User = Depends(auth_dependency),
):
    """Run a question through the LangGraph ReAct workflow with persistent memory."""
    if rag_pipeline is None:
        raise HTTPException(status_code=400, detail="System not initialized")

    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    conv_mgr = get_conversation_manager()

    try:
        thread_id = conv_mgr.ensure_thread(
            resolved_user.user_id,
            owner_scope["tenant_id"],
            thread_id=request.thread_id,
            title=request.question[:80],
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    try:
        import time

        started = time.time()
        trace_meta = {
            "tenant_id": owner_scope["tenant_id"],
            "user_id": resolved_user.user_id,
            "thread_id": thread_id,
        }
        with trace_run("api.query.agentic", metadata=trace_meta):
            agentic_params = inspect.signature(rag_pipeline.query_agentic).parameters
            kwargs: Dict = {}
            if "filter_metadata" in agentic_params:
                kwargs["filter_metadata"] = owner_scope
            if "thread_id" in agentic_params:
                kwargs["thread_id"] = thread_id
            if "checkpointer" in agentic_params:
                kwargs["checkpointer"] = conv_mgr.checkpointer
            if "vector_store" in agentic_params:
                kwargs["vector_store"] = vector_store
            if "visual_retriever" in agentic_params:
                kwargs["visual_retriever"] = visual_retriever

            state = await asyncio.to_thread(
                rag_pipeline.query_agentic,
                request.question,
                request.use_web_search,
                **kwargs,
            )
        _latencies.append((time.time() - started) * 1000)
        answer = state.get("answer", "")
        sources = _extract_agentic_sources(state.get("retrieved") or [])
        tool_calls = state.get("tool_calls_made") or []

        conv_mgr.record_turn(
            thread_id=thread_id,
            owner_id=resolved_user.user_id,
            tenant_id=owner_scope["tenant_id"],
            question=request.question,
            answer=answer,
            metadata={"route": state.get("route", "documents"), "tool_calls": tool_calls},
        )

        return AgenticQueryResponse(
            question=request.question,
            route=state.get("route", "documents"),
            answer=answer,
            web_results=state.get("web_results", []),
            thread_id=thread_id,
            tool_calls=tool_calls,
            sources=sources,
            model=state.get("model_used") or rag_pipeline.model_name,
        )
    except HTTPException:
        raise
    except Exception as exc:
        _metrics_counters["errors"] += 1
        logger.error(f"Agentic query error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/query/agentic/stream")
async def agentic_query_stream(
    request: AgenticQueryRequest,
    user: User = Depends(auth_dependency),
):
    """Stream LangGraph agent tool execution and answer tokens over SSE."""
    if rag_pipeline is None:
        raise HTTPException(status_code=400, detail="System not initialized")

    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    conv_mgr = get_conversation_manager()

    try:
        thread_id = conv_mgr.ensure_thread(
            resolved_user.user_id,
            owner_scope["tenant_id"],
            thread_id=request.thread_id,
            title=request.question[:80],
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    async def event_generator():
        yield _format_sse("thread", {"thread_id": thread_id})
        try:
            build_params = inspect.signature(rag_pipeline.build_agentic_workflow).parameters
            build_kwargs: Dict = {}
            if "filter_metadata" in build_params:
                build_kwargs["filter_metadata"] = owner_scope
            if "checkpointer" in build_params:
                build_kwargs["checkpointer"] = conv_mgr.checkpointer
            if "vector_store" in build_params:
                build_kwargs["vector_store"] = vector_store
            if "visual_retriever" in build_params:
                build_kwargs["visual_retriever"] = visual_retriever

            workflow = rag_pipeline.build_agentic_workflow(request.use_web_search, **build_kwargs)
            stream_iter = workflow.stream(request.question, thread_id=thread_id)
            while True:
                event = await asyncio.to_thread(next, stream_iter, None)
                if event is None:
                    break
                etype = event.get("type", "message")
                if etype == "done":
                    state = event.get("state") or {}
                    answer = state.get("answer", "")
                    sources = _extract_agentic_sources(state.get("retrieved") or [])
                    tool_calls = state.get("tool_calls_made") or []
                    conv_mgr.record_turn(
                        thread_id=thread_id,
                        owner_id=resolved_user.user_id,
                        tenant_id=owner_scope["tenant_id"],
                        question=request.question,
                        answer=answer,
                        metadata={"route": state.get("route", "react"), "tool_calls": tool_calls},
                    )
                    yield _format_sse(
                        "done",
                        {
                            "answer": answer,
                            "thread_id": thread_id,
                            "route": state.get("route", "react"),
                            "sources": sources,
                            "tool_calls": tool_calls,
                            "web_results": state.get("web_results", []),
                            "model": state.get("model_used") or rag_pipeline.model_name,
                        },
                    )
                else:
                    yield _format_sse(etype, event)
        except Exception as exc:
            logger.error(f"Agentic stream error: {exc}")
            yield _format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/conversations")
async def list_conversations(user: User = Depends(auth_dependency)):
    """List persisted conversations owned by the authenticated user."""
    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    threads = get_conversation_manager().list_threads(
        resolved_user.user_id, owner_scope["tenant_id"]
    )
    return {"conversations": [t.to_dict() for t in threads]}


@router.get("/conversations/{thread_id}")
async def get_conversation(thread_id: str, user: User = Depends(auth_dependency)):
    """Retrieve persisted message history for a user-owned conversation thread."""
    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    try:
        messages = get_conversation_manager().get_messages(
            thread_id, resolved_user.user_id, owner_scope["tenant_id"]
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if messages is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"thread_id": thread_id, "messages": messages}


@router.delete("/conversations/{thread_id}")
async def delete_conversation(thread_id: str, user: User = Depends(auth_dependency)):
    """Delete a user-owned conversation thread and its LangGraph checkpoints."""
    resolved_user = _resolve_user(user)
    owner_scope = _tenant_filter(resolved_user)
    try:
        deleted = get_conversation_manager().delete_thread(
            thread_id, resolved_user.user_id, owner_scope["tenant_id"]
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"status": "success", "thread_id": thread_id}


@router.delete("/documents", dependencies=[Depends(admin_dependency)])
async def clear_documents():
    """Clear all documents from the index."""
    global vector_store, visual_retriever, embedder, rag_pipeline

    if vector_store is None:
        raise HTTPException(status_code=400, detail="System not initialized")

    vector_store.clear()
    if visual_retriever is not None:
        visual_retriever.vector_store.clear()
    rag_pipeline = None
    get_cache().invalidate_all()

    return {"status": "success", "message": "All documents cleared"}


@router.post("/save", dependencies=[Depends(admin_dependency)])
async def save_index(path: str = "artifacts/index"):
    """Save the current FAISS index to disk."""
    global vector_store

    if vector_store is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    if not hasattr(vector_store, "save"):
        raise HTTPException(
            status_code=400,
            detail="Disk save is only supported for FAISS vector stores; PostgreSQL persists automatically",
        )

    try:
        safe_path = _safe_index_path(path)
        vector_store.save(str(safe_path))
        return {"status": "success", "path": str(safe_path)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


app.include_router(router)
app.include_router(router, prefix="/api", include_in_schema=False)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
