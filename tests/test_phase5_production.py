"""Phase 5 tests: async ingestion jobs, object storage, observability, security, load, and E2E PDF."""

import asyncio
import json
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import evaluate as eval_script
from src.api import auth, jobs, server
from src.llm import LLMProvider, LLMResponse, LLMUsage
from src.mlops.langsmith_tracing import trace_run
from src.retrieval.vector_db import FAISSVectorStore


class DeterministicEmbedder:
    embedding_dim = 16

    def encode(self, texts, show_progress=False):
        if isinstance(texts, str):
            vec = np.zeros(self.embedding_dim, dtype=np.float32)
            for token in texts.lower().split():
                vec[sum(ord(c) for c in token) % self.embedding_dim] += 1.0
            norm = np.linalg.norm(vec)
            return vec / norm if norm > 0 else vec
        return np.vstack([self.encode(t) for t in texts])


class DeterministicLLM(LLMProvider):
    provider_name = "deterministic"

    def __init__(self, answer_text="Revenue grew 18% in FY2025 [Source 1]."):
        super().__init__(model="deterministic-model")
        self.answer_text = answer_text

    def generate(self, prompt, system_prompt=None, temperature=None, max_tokens=None):
        return LLMResponse(
            text=self.answer_text,
            provider=self.provider_name,
            model=self.model,
            usage=LLMUsage(prompt_tokens=40, completion_tokens=15, total_tokens=55),
            latency_ms=4.0,
        )

    def stream(self, prompt, system_prompt=None, temperature=None, max_tokens=None):
        yield self.answer_text

    def get_chat_model(self, temperature=None, max_tokens=None):
        return None


def _make_pdf_bytes(pages_text):
    import fitz

    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_async_ingestion_jobs_object_storage_and_persistence(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "faiss")
    monkeypatch.setenv("AUTO_INIT_ON_STARTUP", "false")
    monkeypatch.setattr(auth, "_auth", None)
    monkeypatch.setattr(auth, "_rate_limiter", None)
    monkeypatch.setattr(server, "vector_store", None)
    monkeypatch.setattr(server, "visual_retriever", None)
    monkeypatch.setattr(server, "rag_pipeline", None)
    monkeypatch.setattr(server, "embedder", None)

    storage = jobs.ObjectStorage(root_dir=tmp_path / "uploads")
    job_mgr = jobs.IngestionJobManager(db_path=tmp_path / "jobs.db", storage=storage, max_workers=2)
    monkeypatch.setattr(jobs, "_job_manager", job_mgr)

    # Path traversal in filename is neutralized
    saved_obj = storage.save("../evil", "../../user", "doc1", "../../etc/passwd", b"hello")
    assert (tmp_path / "uploads").resolve() in saved_obj.resolve().parents

    jwt_auth = auth.get_auth()
    alice = jwt_auth.create_user("alice", "alice@example.com", tenant_id="tenant_a")
    bob = jwt_auth.create_user("bob", "bob@example.com", tenant_id="tenant_b")

    monkeypatch.setattr(server, "CustomEmbedder", DeterministicEmbedder)
    monkeypatch.setattr(
        server,
        "create_vector_store",
        lambda embedding_dim, **kwargs: FAISSVectorStore(
            embedding_dim=embedding_dim, index_type="flat"
        ),
    )
    monkeypatch.setattr(
        server,
        "_extract_visual_sources",
        lambda path, filename, doc_id: [],
    )
    monkeypatch.setattr(
        server,
        "_extract_upload_text",
        lambda path, filename: [
            (
                "Enterprise SLA uptime guarantee is 99.95% monthly.",
                {"page_number": 1, "content_type": "text"},
            )
        ],
    )

    client = TestClient(server.app)
    resp = client.post(
        "/ingest/upload/async",
        headers={"X-API-Key": alice.api_key},
        files=[("files", ("sla.pdf", b"%PDF-1.7 sla content", "application/pdf"))],
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    # Poll until completed
    final_job = None
    for _ in range(40):
        status_resp = client.get(f"/ingest/jobs/{job_id}", headers={"X-API-Key": alice.api_key})
        assert status_resp.status_code == 200
        final_job = status_resp.json()
        if final_job["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)

    assert final_job is not None
    assert final_job["status"] == "completed"
    assert final_job["chunks_created"] >= 1

    # Bob cannot inspect Alice's job
    assert (
        client.get(f"/ingest/jobs/{job_id}", headers={"X-API-Key": bob.api_key}).status_code == 403
    )

    # Durable job state survives manager restart
    job_mgr.close()
    restarted_mgr = jobs.IngestionJobManager(db_path=tmp_path / "jobs.db", storage=storage)
    persisted = restarted_mgr.get_job(job_id, alice.user_id, "tenant_a")
    assert persisted is not None
    assert persisted.status == "completed"
    restarted_mgr.close()


def test_security_auth_rbac_path_traversal_and_redis_rate_limiter(monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setattr(auth, "_auth", None)
    monkeypatch.setattr(auth, "_rate_limiter", None)

    jwt_auth = auth.get_auth()
    regular = jwt_auth.create_user("user1", "u1@example.com", role="user")
    bearer = jwt_auth.create_access_token(regular.user_id)

    client = TestClient(server.app)

    # Unauthenticated query rejected
    assert client.post("/query", json={"question": "hi"}).status_code == 401

    # Non-admin user rejected from admin endpoints even with valid JWT
    assert (
        client.post("/initialize", headers={"Authorization": f"Bearer {bearer}"}).status_code == 403
    )
    assert (
        client.post(
            "/ingest/load",
            headers={"X-API-Key": regular.api_key},
            json={"index_path": "../../etc/passwd"},
        ).status_code
        == 403
    )

    # Path traversal rejected for admin too
    admin_key = None
    # Verify _safe_index_path rejects traversal outside artifacts/
    with pytest.raises(Exception) as exc:
        server._safe_index_path("../../outside_artifacts")
    assert exc.value.status_code == 400
    _ = admin_key

    # RedisRateLimiter executes sliding-window sorted-set commands on Redis client
    class FakePipe:
        def __init__(self, store):
            self.store = store
            self.ops = []

        def zremrangebyscore(self, key, min_s, max_s):
            self.ops.append(("zrem", key, max_s))

        def zcount(self, key, min_s, max_s):
            self.ops.append(("zcount", key, min_s))

        def zcard(self, key):
            self.ops.append(("zcard", key))

        def zadd(self, key, mapping):
            self.ops.append(("zadd", key, mapping))

        def expire(self, key, ttl):
            self.ops.append(("expire", key, ttl))

        def execute(self):
            out = []
            for op in self.ops:
                if op[0] == "zrem":
                    entries = self.store.setdefault(op[1], {})
                    for k in [m for m, s in entries.items() if s <= op[2]]:
                        del entries[k]
                    out.append(0)
                elif op[0] == "zcount":
                    entries = self.store.get(op[1], {})
                    out.append(sum(1 for s in entries.values() if s >= op[2]))
                elif op[0] == "zcard":
                    out.append(len(self.store.get(op[1], {})))
                elif op[0] == "zadd":
                    self.store.setdefault(op[1], {}).update(op[2])
                    out.append(1)
                elif op[0] == "expire":
                    out.append(True)
            return out

    class FakeRedis:
        def __init__(self):
            self.data = {}

        def pipeline(self):
            return FakePipe(self.data)

    limiter = auth.RedisRateLimiter(
        requests_per_minute=2, requests_per_hour=10, redis_client=FakeRedis()
    )
    assert limiter.is_allowed("u1") is True
    assert limiter.is_allowed("u1") is True
    assert limiter.is_allowed("u1") is False


def test_observability_metrics_tracing_and_mlflow_eval(monkeypatch, tmp_path):
    meta = {}
    with trace_run("unit.trace", metadata=meta):
        time.sleep(0.01)
    assert meta["latency_ms"] >= 5.0

    # MLflow/ExperimentTracker evaluation run logging
    out_json = tmp_path / "eval_out.json"
    eval_script.main(
        dataset_path="data/evaluation/ragas_dataset.json",
        output_path=str(out_json),
        track_mlflow=True,
        experiment_name="phase5-test-eval",
    )
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["num_samples"] >= 100
    assert payload["evaluation"]["evaluation_type"] == "offline_proxy"


@pytest.mark.anyio
async def test_concurrent_load_and_end_to_end_pdf_workflow(monkeypatch, tmp_path):
    pytest.importorskip("fitz")
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "faiss")
    monkeypatch.setenv("AUTO_INIT_ON_STARTUP", "false")
    monkeypatch.setattr(server, "vector_store", None)
    monkeypatch.setattr(server, "visual_retriever", None)
    monkeypatch.setattr(server, "rag_pipeline", None)
    monkeypatch.setattr(server, "embedder", None)
    monkeypatch.setattr(server, "_latencies", server.deque(maxlen=1000))
    monkeypatch.setattr(
        server,
        "_metrics_counters",
        {"errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    )

    storage = jobs.ObjectStorage(root_dir=tmp_path / "e2e_uploads")
    job_mgr = jobs.IngestionJobManager(db_path=tmp_path / "e2e_jobs.db", storage=storage)
    monkeypatch.setattr(jobs, "_job_manager", job_mgr)

    monkeypatch.setattr(server, "CustomEmbedder", DeterministicEmbedder)
    monkeypatch.setattr(
        server,
        "create_vector_store",
        lambda embedding_dim, **kwargs: FAISSVectorStore(
            embedding_dim=embedding_dim, index_type="flat"
        ),
    )
    monkeypatch.setattr(
        "src.llm.providers.create_llm_provider",
        lambda **kwargs: DeterministicLLM("Revenue grew 18% in FY2025 [Source 1]."),
    )
    monkeypatch.setattr(
        "src.llm.create_llm_provider",
        lambda **kwargs: DeterministicLLM("Revenue grew 18% in FY2025 [Source 1]."),
    )
    monkeypatch.setattr(server.config.visual, "enable_visual_retrieval", False)

    # Real multi-page PDF generated in-memory
    pdf_bytes = _make_pdf_bytes(
        [
            "# Executive Summary\nFY2025 revenue grew 18% driven by cloud subscriptions.",
            "# Risk Overview\nCurrency volatility impacted EMEA bookings by 2%.",
        ]
    )

    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        up = await client.post(
            "/ingest/upload",
            files=[("files", ("e2e_report.pdf", pdf_bytes, "application/pdf"))],
        )
        assert up.status_code == 200
        assert up.json()["chunks_created"] >= 2

        server.rag_pipeline.enable_reranking = False

        # Verify grounded answer + page citation
        q1 = await client.post(
            "/query", json={"question": "How much did revenue grow in FY2025?", "top_k": 3}
        )
        assert q1.status_code == 200
        q1_data = q1.json()
        assert "18%" in q1_data["answer"]
        assert q1_data["trace_id"]
        assert q1_data["sources"][0]["source_file"] == "e2e_report.pdf"
        assert q1_data["sources"][0]["page"] == 1

        # Concurrent load test: 20 concurrent queries
        latencies = []

        async def _hit(i):
            t0 = time.perf_counter()
            r = await client.post(
                "/query", json={"question": f"FY2025 revenue growth query {i}", "top_k": 2}
            )
            assert r.status_code == 200
            latencies.append((time.perf_counter() - t0) * 1000)

        await asyncio.gather(*(_hit(i) for i in range(20)))
        p95 = sorted(latencies)[int(len(latencies) * 0.95)]
        assert p95 < 2000.0

        metrics_res = await client.get("/metrics")
        assert metrics_res.status_code == 200
        m = metrics_res.json()
        assert m["requests"] == 21
        assert m["errors"] == 0
        assert m["total_tokens"] == 21 * 55

    job_mgr.close()
