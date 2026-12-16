# Multimodal RAG System for Document Intelligence

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)](https://fastapi.tiangolo.com/)

A production-grade Retrieval-Augmented Generation (RAG) system for intelligent document processing. This system extracts information from PDF documents using advanced machine learning techniques, performs hybrid retrieval, and generates accurate answers using large language models.

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Supported Models](#supported-models)
- [Testing](#testing)
- [Deployment](#deployment)
- [Architecture](#architecture)
- [License](#license)

## Features

### Document Processing
- PDF text extraction with PyMuPDF
- Image extraction and captioning (BLIP), including standalone image OCR
- Page-accurate table extraction with a pdfplumber fallback for clean Docker environments
- OCR fallback for scanned or low-text PDF pages using Tesseract
- Upload size, file-content, duplicate-document, and provenance validation

### Retrieval System
- Dense vector search using FAISS
- Sparse retrieval with BM25
- Reciprocal Rank Fusion (RRF) for hybrid results
- Cross-encoder reranking (MS-MARCO)
- Query expansion with synonyms and HyDE

### Production Capabilities
- JWT-based authentication
- API key validation
- Redis caching layer
- Rate limiting per user
- RAGAS-style evaluation metrics
- LangGraph agentic routing between document retrieval and web search
- LangSmith tracing and latency instrumentation
- Production `/metrics` endpoint and concurrent load testing

### Evaluation and Benchmarking
- Ten preliminary examples in `data/evaluation/ragas_dataset.json`; the
  redistributable 52-question expansion is in
  `data/evaluation/public_questions.json` and each question is marked
  `review_required: true`.
- Context Precision, Context Recall, and Faithfulness reporting
- FAISS/dense, BM25, hybrid, and reranked retrieval comparison
- Recall@K, MRR@K, mean latency, and P95 latency measurements

### Interfaces
- Gradio web interface
- FastAPI REST endpoints
- Command-line interface

## Project Structure

```
multimodal-rag-system/
├── src/
│   ├── api/                # REST API server
│   │   ├── server.py       # FastAPI application
│   │   ├── auth.py         # Authentication module
│   │   └── cache.py        # Caching layer
│   ├── web/                # Web interface
│   │   └── app.py          # Gradio application
│   ├── preprocessing/      # Document processing
│   │   ├── pdf_parser.py   # PDF extraction
│   │   └── chunking.py     # Text chunking
│   ├── embeddings/         # Embedding models
│   ├── retrieval/          # RAG components
│   │   ├── rag_pipeline.py # Main pipeline
│   │   ├── vector_db.py    # Vector store
│   │   └── reranker.py     # Cross-encoder
│   ├── evaluation/         # Metrics
│   └── utils/              # Utilities
├── tests/                  # Unit tests
├── data/                   # Documents
├── artifacts/              # Saved indexes
└── k8s/                    # Kubernetes manifests
```

## Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-compatible GPU (recommended: 6GB+ VRAM)
- Ollama (for LLM inference)

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd multimodal-rag-system

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Python 3.12 on Windows uses the compatible PyTorch 2.2.2 wheel.

# Download Ollama model
ollama pull llama3.1:8b
```

## Usage

### Command Line Interface

```bash
# Ingest documents
python -m src.main ingest -i data/raw/ -o artifacts/index

# Interactive query mode
python -m src.main query -i artifacts/index --interactive --model llama3
```

### Web Interface

```bash
python -m src.web.app
```

Access the interface at `http://localhost:7860`

### REST API

```bash
python -m src.api.server
```

API documentation available at `http://localhost:8000/docs`

Additional production endpoints:

- `POST /query/agentic` — route a question through the agentic workflow
- `GET /metrics` — request count and P50/P95/max latency

Authentication is disabled by default for local development. Set
`AUTH_ENABLED=true`, `ENVIRONMENT=production`, `JWT_SECRET_KEY`, and
`ADMIN_API_KEY` to require Bearer JWT or `X-API-Key` authentication on query,
ingestion, initialization, saving, and deletion routes.

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/status` | GET | System status |
| `/ingest/upload` | POST | Upload documents |
| `/ingest/load` | POST | Load existing index |
| `/query` | POST | Submit query |

## Supported Models

| Model | VRAM | Inference Speed | Response Quality |
|-------|------|-----------------|------------------|
| Llama 3.1 8B | 4.9 GB | High | Excellent |
| Mistral 7B | 4.1 GB | High | Excellent |
| Phi-3 Mini | 2.2 GB | Very High | Good |
| Qwen2 1.5B | 0.9 GB | Very High | Moderate |

## Testing

```bash
pytest tests/ -v
```

The repository includes unit tests for chunking, FAISS storage, retrieval, the
RAG pipeline, and reranking. Run them in an activated environment with the
dependencies from `requirements.txt` installed.

### Verification status (2026-12-16)

- `git diff --check`: **PASS**
- `pytest tests -q`: **PASS** — 29 passed in 11.28s in the local Windows
  virtualenv.
- `ruff check src tests scripts`: **PASS**.
- `black src tests scripts`: **PASS** — 48 files unchanged after formatting.
- `git diff --check`: **PASS**.
- `pip install -r requirements.txt`: **PASS** with the Python 3.12-compatible
  PyTorch 2.2.2 and FAISS 1.8.0 pins.
- `docker compose config --quiet`: **PASS** with validation-only secrets.
- `python scripts/evaluate.py`: **PASS**; 10 samples produced the explicitly
  labeled `offline_proxy` report (`context_precision=0.5251082251`,
  `context_recall=0.4228604729`, `faithfulness=0.4228604729`). These are
  lexical proxy values, not official RAGAS scores, and no accuracy claim is
  made from the preliminary set.
- `docker build`: **NOT RUN TO COMPLETION** — the Docker daemon returned HTTP
  500 from the Windows Docker Desktop engine.
- Official RAGAS scoring, GPU inference, Redis-backed caching, LangSmith
  tracing, OCR/Tesseract, BLIP captioning, Ollama, and live API load testing:
  **NOT RUN** in this workspace because their services, credentials, system
  binaries, model downloads, or hardware were unavailable.

To reproduce the full test result in a healthy environment:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest tests -v
```

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for detailed deployment instructions covering:

- Docker containerization
- Hugging Face Spaces
- AWS EC2 and Google Cloud
- Kubernetes orchestration
- CI/CD pipelines

## Architecture

```
Input Query
    │
    ▼
Query Expansion (Synonyms, HyDE)
    │
    ▼
Hybrid Retrieval (Dense + BM25)
    │
    ▼
Cross-Encoder Reranking
    │
    ▼
LLM Generation (Ollama)
    │
    ▼
Response with Citations
```

### Performance Metrics

| Metric | Value |
|--------|-------|
| Average Response Time | NOT MEASURED in this workspace |
| Retrieval Method | Hybrid RRF with optional cross-encoder reranking |
| Reranking Improvement | NOT MEASURED; benchmark with `RAGBenchmark.benchmark_retrievers()` |
| GPU Memory Usage | Hardware/model dependent; NOT MEASURED |

For a measured concurrency run against the deployed API:

```bash
python scripts/load_test.py --requests 100 --concurrency 10
```

This reports successful requests, errors, mean latency, P50 latency, and P95
latency. The values are environment- and model-dependent and should be
generated after deployment rather than treated as fixed project constants.

## Current limitations

- FAISS and BM25 state are process-local; production deployment is deliberately
  configured for one worker and one Kubernetes replica until a shared retrieval
  backend is introduced.
- LangSmith, official RAGAS scoring, web search, BLIP captioning, OCR, Ollama,
  Redis, and GPU execution require their respective optional services,
  credentials, system packages, or hardware.
- The Docker daemon and optional external providers must be available before
  claiming deployment, GPU, live latency, LangSmith, Redis, OCR, BLIP, Ollama,
  or official RAGAS results.

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).

---

## Contact

**Harsh Kushwaha** — Developer & Maintainer 
- Portfolio: [https://portfolio-harsh7x.vercel.app/](https://portfolio-harsh7x.vercel.app/) 
- GitHub: [https://github.com/harshkushwaha7x](https://github.com/harshkushwaha7x)  
- LinkedIn: [https://linkedin.com/in/harshkushwaha7x](https://www.linkedin.com/in/harsh-kushwaha-7x/)  
- Email: harshkushwaha4151@gmail.com  

---

<div align="center">
Made by **Harsh Kushwaha**
</div>
