# Deployment Guide

This guide covers deploying the Multimodal Agentic RAG platform with Docker Compose, Kubernetes, and standalone processes, plus running smoke, load, and evaluation verification.

## Table of Contents

- [Docker Compose (Recommended)](#docker-compose-recommended)
- [Docker Image](#docker-image)
- [Kubernetes](#kubernetes)
- [Environment Configuration](#environment-configuration)
- [Smoke & Load Testing](#smoke--load-testing)
- [Evaluation & Experiment Tracking](#evaluation--experiment-tracking)
- [Production Checklist](#production-checklist)

---

## Docker Compose (Recommended)

`docker-compose.yml` provisions five integrated services:
1. `rag-app` — FastAPI API gateway (`:8000`) connected to PostgreSQL (`pgvector`), Redis, and MLflow
2. `rag-web` — Gradio UI (`:7860`) communicating with `rag-app` over HTTP/SSE (`RAG_API_URL=http://rag-app:8000`)
3. `postgres` — PostgreSQL + `pgvector` initialized via `scripts/init_db.sql`
4. `redis` — Redis 7 for shared caching, rate limiting, and ingestion queue dispatch
5. `mlflow` — MLflow tracking server (`:5000`) backed by PostgreSQL

### Required Secrets

Create a `.env` file (starting from `.env.example`) with:

```env
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=strong-postgres-password
POSTGRES_DB=rag_db
JWT_SECRET_KEY=long-random-jwt-secret
ADMIN_API_KEY=long-random-admin-api-key
```

### Start Services

```bash
# GPU environment
docker compose up --build -d

# CPU-only environment (no NVIDIA GPU required)
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up --build -d

# View logs
docker compose logs -f rag-app rag-web

# Stop services
docker compose down
```

---

## Docker Image

```bash
# Build image
docker build -t multimodal-rag:latest .

# Run API server
docker run -p 8000:8000 -e VECTOR_STORE_BACKEND=faiss multimodal-rag:latest

# Run Gradio UI connected to an API server
docker run -p 7860:7860 -e RAG_API_URL=http://host.docker.internal:8000 multimodal-rag:latest python3 -m src.web.app
```

---

## Kubernetes

Manifests are in `k8s/deployment.yaml`:

1. Create the namespace and secrets out-of-band (never commit secrets):
   ```bash
   kubectl apply -f k8s/deployment.yaml
   kubectl -n rag-system create secret generic rag-secrets \
     --from-literal=JWT_SECRET_KEY="$(openssl rand -hex 32)" \
     --from-literal=ADMIN_API_KEY="$(openssl rand -hex 32)"
   ```
2. `rag-web` runs as a lightweight HTTP client pointing to `http://rag-api:8000` (no GPU required on the UI pod).
3. `rag-ingress` rewrites `/api(/|$)(.*)` to `/$2` when routing to `rag-api:8000` and routes `/` to `rag-web:7860`. FastAPI also exposes `/api/*` directly.
4. To use PostgreSQL + `pgvector` in Kubernetes, set `VECTOR_STORE_BACKEND=postgres` and provide `POSTGRES_HOST`, `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD` in `rag-config` / `rag-secrets`.

---

## Environment Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `VECTOR_STORE_BACKEND` | `postgres` | `postgres` (pgvector) or `faiss` |
| `POSTGRES_HOST` / `POSTGRES_PORT` | `localhost` / `5432` | PostgreSQL endpoint |
| `REDIS_HOST` / `REDIS_PORT` | `localhost` / `6379` | Redis endpoint for cache & `RedisRateLimiter` |
| `AUTH_ENABLED` | `false` (`true` in prod) | Enforce Bearer JWT / `X-API-Key` authentication |
| `LLM_PROVIDER` | *(empty = local HF)* | `groq`, `openrouter`, `openai`, or `ollama` |
| `LLM_FALLBACK_PROVIDERS` | *(empty)* | Comma-separated fallback provider chain |
| `ENABLE_VISUAL_RETRIEVAL` | `true` | Enable CLIP/SigLIP page & image indexing |
| `CHECKPOINT_DB_PATH` | `artifacts/checkpoints/conversations.db` | SQLite LangGraph conversation checkpoints |
| `OBJECT_STORAGE_DIR` | `artifacts/uploads` | Durable uploaded binary storage (or set `S3_BUCKET`) |
| `INGESTION_JOBS_DB_PATH` | `artifacts/jobs/ingestion_jobs.db` | Durable async ingestion job registry |
| `LANGCHAIN_TRACING_V2` | `false` | Set `true` with `LANGCHAIN_API_KEY` for LangSmith |

---

## Smoke & Load Testing

After starting the API server, verify the end-to-end pipeline:

```bash
# End-to-end deployment smoke test
python scripts/smoke_test.py --url http://localhost:8000 --api-key "$ADMIN_API_KEY"

# Concurrent query load test
python scripts/load_test.py --url http://localhost:8000/query --requests 100 --concurrency 10
```

Health & observability endpoints:
- `GET /health` — liveness
- `GET /ready` — readiness (pipeline & vector store initialized)
- `GET /status` — document count & active model
- `GET /metrics` — request count, errors, P50/P95/max latency, and cumulative token usage

---

## Evaluation & Experiment Tracking

Run the fixed 112-question evaluation dataset and 6-experiment retrieval benchmark:

```bash
# 6-experiment retrieval benchmark (dense, BM25, hybrid, reranked, query expansion, HyDE)
python scripts/benchmark_retrieval.py --output artifacts/evaluation/retrieval_benchmark.json

# RAGAS / proxy evaluation with MLflow tracking
python scripts/evaluate.py --dataset data/evaluation/ragas_dataset.json --output artifacts/evaluation/eval_report.json
```

---

## Production Checklist

| Item | Status |
|------|--------|
| Set `ENVIRONMENT=production` & `AUTH_ENABLED=true` | [ ] |
| Provide strong `JWT_SECRET_KEY` and `ADMIN_API_KEY` via Secrets | [ ] |
| Use PostgreSQL + `pgvector` (`VECTOR_STORE_BACKEND=postgres`) | [ ] |
| Enable Redis caching & `RedisRateLimiter` (`REDIS_HOST`, `RAG_CACHE_ENABLED=true`) | [ ] |
| Persist `/app/artifacts` (checkpoints, object uploads, job DB, visual assets) | [ ] |
| Configure `LLM_PROVIDER` + `LLM_FALLBACK_PROVIDERS` and API keys | [ ] |
| Enable LangSmith (`LANGCHAIN_TRACING_V2=true`) and MLflow (`MLFLOW_TRACKING_URI`) | [ ] |
| Run `scripts/smoke_test.py` and `scripts/load_test.py` after deploy | [ ] |
