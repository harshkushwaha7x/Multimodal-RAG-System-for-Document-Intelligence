# Multimodal Agentic RAG Platform for Document Intelligence

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)](https://fastapi.tiangolo.com/)

An enterprise-grade **Agentic Multimodal Retrieval-Augmented Generation (RAG)** platform for document intelligence. It combines a LangGraph ReAct tool-calling agent, CLIP/SigLIP visual retrieval, hybrid dense + BM25 search with cross-encoder reranking, deterministic citation verification, tenant-isolated PostgreSQL + `pgvector` persistence, Redis caching/rate limiting, and real-time SSE streaming.

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Supported LLM Providers & Models](#supported-llm-providers--models)
- [Evaluation & Benchmarking](#evaluation--benchmarking)
- [Testing & Verification Status](#testing--verification-status)
- [Deployment](#deployment)
- [Architecture](#architecture)
- [License](#license)

## Features

### Agentic AI (LangGraph ReAct + Persistent Memory)
- **LLM-driven tool calling** via LangGraph `StateGraph`, `bind_tools()`, `SafeToolNode`, and conditional tool routing (`src/retrieval/agentic_workflow.py`)
- **Document intelligence tools** (`src/retrieval/agent_tools.py`): `retrieve_documents`, `compare_documents`, `summarize_document`, `extract_tables`, `search_document_images`, `verify_citations`, plus optional `search_web` and `read_webpage`
- **Loop & policy guardrails**: `max_tool_calls` budget, per-tool timeouts, structured error handling, and strict document-only vs. hybrid web policies
- **Persistent conversation memory** (`src/retrieval/memory.py`) backed by SQLite + `SqliteSaver` checkpoints with strict user/tenant ownership isolation
- **Real-time SSE streaming** (`/query/stream`, `/query/agentic/stream`) integrated into the Gradio chat UI

### Multimodal Document Intelligence
- **Structure-, table-, and parent-child-aware chunking** (`StructureAwareChunker`) detecting headings, keeping pipe tables intact, and linking child chunks to section `parent_id` blocks
- **PDF & OCR ingestion**: PyMuPDF text extraction, `pdfplumber` page-accurate table extraction, Tesseract OCR fallback for low-text/scanned pages, and standalone image OCR (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`)
- **Genuine visual retrieval** (`src/embeddings/visual_embedder.py`, `src/retrieval/visual_retriever.py`): CLIP (`openai/clip-vit-base-patch32`, `clip-vit-large-patch14`) and SigLIP (`google/siglip-base-patch16-224`, `siglip-so400m-patch14-384`) embeddings for text-to-image, image-to-image, and image-to-text retrieval
- **Page-level visual citations**: renders PDF pages and links `image_path` and `page_image_path` metadata on citations

### Hybrid Retrieval, Grounding & Citations
- **Hybrid search**: dense embeddings (`PostgreSQL + pgvector` or `FAISS`) + sparse `BM25` fused via Reciprocal Rank Fusion (RRF), plus optional cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), query expansion, and HyDE
- **Deterministic citation verification** (`src/retrieval/citation_verifier.py`): validates structured JSON citations or `[Source N]` tags against retrieved chunks, page numbers, tenant scope, and lexical support with automatic correction or explicit abstention

### Enterprise Backend, Security & Observability
- **Multi-tenant isolation**: `owner_id` and `tenant_id` enforced across `PostgresVectorStore`, `FAISSVectorStore`, `SparseRetriever`, `VisualRetriever`, Redis cache keys, conversations, and background jobs
- **Durable async ingestion & object storage** (`src/api/jobs.py`): persists uploaded binaries under `artifacts/uploads/` (with optional S3 mirroring) and processes background jobs via `POST /ingest/upload/async`
- **Security & rate limiting** (`src/api/auth.py`): Bearer JWT and constant-time HMAC-verified API keys, RBAC admin endpoints, path-traversal checks, upload magic-byte verification, and `RedisRateLimiter` sliding-window rate limits (with automatic in-memory fallback)
- **Observability**: LangSmith `trace_run()` latency spans, MLflow `ExperimentTracker` evaluation logging, and enriched `/metrics` (requests, errors, P50/P95/max latency, token totals)

### Interfaces
- **Gradio Web UI** (`src/web/app.py`): thin HTTP client connected to FastAPI (`RAG_API_URL`) with SSE streaming, provider/model selection, saved conversation thread resume, PDF/image uploads, and visual search
- **FastAPI REST API** (`src/api/server.py`): exposed at both root `/` and `/api/*` for Kubernetes Ingress compatibility
- **CLI** (`src/main.py`): `ingest`, `query`, `evaluate`, and `serve` (launching `uvicorn`)

## Project Structure

```
Multimodal-RAG-System-for-Document-Intelligence/
├── src/
│   ├── api/
│   │   ├── server.py              # FastAPI gateway (root + /api routes, SSE, jobs, conversations)
│   │   ├── auth.py                # JWT / API-key auth, RBAC, RedisRateLimiter
│   │   ├── cache.py               # Tenant-scoped Redis / in-memory cache
│   │   └── jobs.py                # ObjectStorage & SQLite/Redis IngestionJobManager
│   ├── llm/
│   │   └── providers.py           # Groq, OpenRouter, OpenAI-compatible, Ollama & fallback chain
│   ├── embeddings/
│   │   ├── custom_embedder.py     # Dense text embeddings (MPNet, BGE, E5, MiniLM)
│   │   └── visual_embedder.py     # CLIP / SigLIP vision-language embeddings
│   ├── preprocessing/
│   │   ├── chunking.py            # StructureAwareChunker, TextChunker, SemanticChunker
│   │   ├── pdf_parser.py          # PyMuPDF, pdfplumber, Tesseract OCR, page renderer
│   │   ├── cv_pipeline.py         # Image enhancement & OCR
│   │   └── ingestion.py           # Upload validation, PDF/image text & visual asset extraction
│   ├── retrieval/
│   │   ├── vector_db.py           # PostgresVectorStore (pgvector) & FAISSVectorStore
│   │   ├── hybrid_search.py       # Tenant-filtered Dense, BM25, and RRF HybridRetriever
│   │   ├── visual_retriever.py    # VisualRetriever & MultimodalHybridRetriever
│   │   ├── reranker.py            # Cross-encoder reranker
│   │   ├── agent_tools.py         # LangGraph document, table, visual, citation & web tools
│   │   ├── agentic_workflow.py    # LangGraph ReAct workflow & SafeToolNode
│   │   ├── citation_verifier.py   # Deterministic citation verification & abstention
│   │   ├── memory.py              # Persistent SQLite conversation & SqliteSaver checkpointing
│   │   └── rag_pipeline.py        # End-to-end RAGPipeline + SSE stream_query()
│   ├── evaluation/
│   │   ├── ragas_evaluation.py    # Official RAGAS & labeled offline_proxy evaluator
│   │   ├── benchmarking.py        # 6-experiment retrieval & before/after reranking benchmark
│   │   ├── hallucination_detector.py
│   │   └── metrics.py
│   ├── mlops/
│   │   ├── experiment_tracker.py  # MLflow experiment & artifact tracking
│   │   └── langsmith_tracing.py   # LangSmith trace spans & decorator
│   ├── web/
│   │   └── app.py                 # Gradio streaming HTTP client for FastAPI
│   └── main.py                    # CLI (ingest, query, evaluate, serve)
├── scripts/
│   ├── init_db.sql                # PostgreSQL + pgvector + idempotent MLflow DB init
│   ├── build_eval_dataset.py      # Generates 112-question multi-type benchmark & corpus
│   ├── benchmark_retrieval.py     # 6-experiment retrieval benchmark (JSON + CSV)
│   ├── evaluate.py                # RAGAS / offline_proxy evaluation + MLflow logging
│   ├── smoke_test.py              # Deployment end-to-end smoke test
│   └── load_test.py               # Concurrent load test script
├── data/evaluation/
│   ├── benchmark_corpus.json      # 41 multi-type corpus chunks
│   ├── ragas_dataset.json         # 112 annotated multi-type QA examples
│   └── public_questions.json      # 52 public benchmark questions
├── tests/                         # Unit, integration, agentic, multimodal, security & load tests
├── docker-compose.yml             # API + Gradio Web + pgvector + MLflow + Redis
├── docker-compose.cpu.yml         # CPU-only override for Docker Compose
└── k8s/deployment.yaml            # Kubernetes manifests (rag-api, rag-web, Ingress /api rewrite)
```

## Installation

### Prerequisites
- Python 3.10+ (Windows Python 3.12 supported)
- Optional: Docker & Docker Compose (for PostgreSQL + `pgvector`, Redis, and MLflow)
- Optional: CUDA GPU and/or hosted LLM keys (`GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`) or local Ollama

### Local Setup

```bash
git clone https://github.com/harshkushwaha7x/Multimodal-RAG-System-for-Document-Intelligence.git
cd Multimodal-RAG-System-for-Document-Intelligence

python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux/macOS

pip install -r requirements.txt
cp .env.example .env        # Configure VECTOR_STORE_BACKEND, LLM_PROVIDER, secrets
```

## Usage

### 1. Start the FastAPI Backend

```bash
# Via CLI
python -m src.main serve --host 0.0.0.0 --port 8000

# Or directly via Uvicorn
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`

### 2. Start the Gradio Web UI (Connected to FastAPI)

```bash
set RAG_API_URL=http://localhost:8000   # export RAG_API_URL=http://localhost:8000 on Linux/macOS
python -m src.web.app
```

Access the UI at `http://localhost:7860`.

### 3. CLI Ingestion & Querying

```bash
# Ingest documents into a local FAISS index
python -m src.main ingest --input data/raw/ --output artifacts/index

# Interactive query mode
python -m src.main query --index artifacts/index --interactive --model qwen2
```

## API Reference

All routes are available at `/` and `/api/*`.

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/health` | GET | Public | Liveness probe |
| `/ready` | GET | Public | Readiness probe (requires initialized pipeline) |
| `/status` | GET | Public | Current vector count and model name |
| `/metrics` | GET | Public | Requests, errors, P50/P95/max latency, token totals |
| `/initialize` | POST | Admin | Initialize configured vector store (`postgres` or `faiss`) & LLM provider |
| `/ingest/upload` | POST | User | Synchronously upload & index PDFs/images (text, tables, visual pages) |
| `/ingest/upload/async` | POST | User | Queue durable background ingestion job (`202 Accepted`) |
| `/ingest/jobs` | GET | User | List user's background ingestion jobs |
| `/ingest/jobs/{job_id}` | GET | User | Poll background ingestion job status |
| `/ingest/load` | POST | Admin | Load a saved FAISS index from `artifacts/` |
| `/documents` | GET | User | List documents owned by the authenticated user |
| `/documents/{document_id}` | DELETE | User | Delete an owned document's chunks |
| `/documents` | DELETE | Admin | Clear all indexed chunks |
| `/query` | POST | User | Tenant-scoped hybrid RAG query with verified citations & `trace_id` |
| `/query/stream` | POST | User | SSE token + source streaming for RAG queries |
| `/query/agentic` | POST | User | LangGraph ReAct agent query with persistent `thread_id` |
| `/query/agentic/stream` | POST | User | SSE streaming of tool execution (`tool_start`/`tool_end`) and tokens |
| `/query/visual` | POST | User | Text-to-image visual retrieval over indexed figures & rendered pages |
| `/query/visual/image` | POST | User | Image-to-image and image-to-text visual similarity search |
| `/conversations` | GET | User | List user-owned conversation threads |
| `/conversations/{thread_id}` | GET | User | Retrieve persisted conversation history |
| `/conversations/{thread_id}` | DELETE | User | Delete a conversation thread and its LangGraph checkpoints |

## Supported LLM Providers & Models

Configure via `LLM_PROVIDER` (`groq`, `openrouter`, `openai`, `ollama`, or leave unset for local HuggingFace) and optional `LLM_FALLBACK_PROVIDERS`:

| Provider | Default Model | Transport |
|----------|---------------|-----------|
| `groq` | `llama-3.1-8b-instant` | OpenAI-compatible API (`GROQ_API_KEY`) |
| `openrouter` | `openai/gpt-4o-mini` | OpenAI-compatible API (`OPENROUTER_API_KEY`) |
| `openai` | `gpt-4o-mini` | Any OpenAI-compatible `OPENAI_BASE_URL` |
| `ollama` | `qwen2:1.5b` | Local Ollama server (`OLLAMA_BASE_URL`) |
| Local HuggingFace | `google/flan-t5-base` / `Qwen/Qwen2-1.5B-Instruct` | In-process `transformers` |

## Evaluation & Benchmarking

The benchmark corpus (`data/evaluation/benchmark_corpus.json`, 41 chunks) and fixed 112-question multi-type dataset (`data/evaluation/ragas_dataset.json`) cover `direct_factual`, `table`, `scanned_document`, `image_based`, `comparison`, `multi_document`, and `no_answer` queries.

```bash
# Run all 6 retrieval experiments on the same dataset (JSON + CSV)
python scripts/benchmark_retrieval.py --offline-embedder --output artifacts/evaluation/retrieval_benchmark.json

# Run full neural embeddings + cross-encoder reranking benchmark
python scripts/benchmark_retrieval.py --output artifacts/evaluation/retrieval_benchmark.json

# Run evaluation + MLflow tracking (official RAGAS when LLM/evaluator configured, else offline_proxy)
python scripts/evaluate.py --dataset data/evaluation/ragas_dataset.json --output artifacts/evaluation/offline_proxy.json
```

## Testing & Verification Status

### Verification Status (2026-12-16)

- `pytest -v`: **54 passed** in 29.06s across:
  - Core chunking & FAISS tests (`tests/test_core.py`, `tests/test_rag.py`)
  - Ingestion, PDF table mapping & OCR fallback (`tests/test_ingestion_helpers.py`, `tests/test_pdf_helpers.py`, `tests/test_security_and_ocr.py`)
  - Phase 1 architecture, SQL schema, pgvector queries, tenant isolation, Gradio HTTP client, CLI `serve`, & K8s manifest (`tests/test_phase1_architecture.py`)
  - Phase 2 multi-provider LLM, LangGraph ReAct tool calling, loop/timeout guards, SQLite checkpoints, & SSE streaming (`tests/test_phase2_agentic.py`)
  - Phase 3 `StructureAwareChunker`, `CitationVerifier`, 112-question dataset, RAGAS/proxy & 6-experiment retrieval benchmark (`tests/test_phase3_rag_quality.py`)
  - Phase 4 CLIP/SigLIP `VisualEmbedder`, `VisualRetriever`, PDF page rendering, & `/query/visual*` endpoints (`tests/test_phase4_multimodal.py`)
  - Phase 5 async ingestion jobs, `ObjectStorage`, RBAC/traversal security, `RedisRateLimiter`, LangSmith/MLflow hooks, 20-way concurrent load test, & end-to-end PDF workflow (`tests/test_phase5_production.py`)
- `ruff check src/ tests/ scripts/`: **PASS** (`All checks passed!`)
- `black --check src/ tests/ scripts/`: **PASS** (`63 files would be left unchanged`)
- `scripts/benchmark_retrieval.py --offline-embedder`: **PASS** across 107 answerable queries (`exp1_dense_only` through `exp6_hybrid_reranked_hyde`, saved to `artifacts/evaluation/retrieval_benchmark.{json,csv}`)
- `scripts/evaluate.py`: **PASS** across 112 samples (`evaluation_type: "offline_proxy"`).
- **Not executed live in this offline sandbox**: live Docker daemon container builds, live PostgreSQL/Redis/MLflow server integration, live hosted Groq/OpenRouter/LangSmith API calls, and downloading remote HuggingFace/CLIP/Tesseract weights.

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for Docker Compose (GPU and CPU-only `docker-compose.cpu.yml`), Kubernetes (`k8s/deployment.yaml`), smoke testing (`scripts/smoke_test.py`), and load testing (`scripts/load_test.py`).

## Architecture

```
Gradio UI (src/web/app.py) ──HTTP/SSE──▶ FastAPI Gateway (src/api/server.py)
                                              │
          ┌───────────────────────────────────┼───────────────────────────────────┐
          ▼                                   ▼                                   ▼
Auth & RedisRateLimiter          Ingestion & ObjectStorage              LangGraph ReAct Agent
(JWT / API-Key / Tenant)         (Sync & Async Jobs + OCR/PDF)          (Tools + SQLite Checkpoints)
          │                                   │                                   │
          └──────────────────────▶ Shared Persistence & Retrieval ◀───────────────┘
                                   • PostgreSQL + pgvector (or FAISS)
                                   • Hybrid Dense + BM25 + RRF + Reranker
                                   • CLIP / SigLIP VisualRetriever
                                   • Redis Cache · MLflow · LangSmith
```

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).

---

## Contact

**Harsh Kushwaha** — Developer & Maintainer
- Portfolio: [https://portfolio-harsh7x.vercel.app/](https://portfolio-harsh7x.vercel.app/)
- GitHub: [https://github.com/harshkushwaha7x](https://github.com/harshkushwaha7x)
- LinkedIn: [https://linkedin.com/in/harshkushwaha7x](https://www.linkedin.com/in/harsh-kushwaha-7x/)
- Email: harshkushwaha4151@gmail.com
