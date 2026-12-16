"""Phase 1 architecture tests: persistence, tenant isolation, UI-API wiring, CLI, and K8s."""

from pathlib import Path
import sys
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import main as cli_main
from src.api import auth, cache, server
from src.retrieval.hybrid_search import DenseRetriever, HybridRetriever, SparseRetriever
from src.retrieval.rag_pipeline import RAGPipeline
from src.retrieval.vector_db import (
    Document,
    FAISSVectorStore,
    PostgresVectorStore,
    create_vector_store,
)
from src.web import app as web_app


class FakeCursor:
    def __init__(self, rows=None):
        self.executed = []
        self._rows = rows or []
        self.rowcount = 1

    def execute(self, query, params=None):
        self.executed.append((query, params))

    def fetchall(self):
        return self._rows

    def fetchone(self):
        if "format_type" in (self.executed[-1][0] if self.executed else ""):
            return ("vector",)
        if "SELECT COUNT(*)" in (self.executed[-1][0] if self.executed else ""):
            return (0,)
        return self._rows[0] if self._rows else None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeConnection:
    def __init__(self, rows=None):
        self.closed = 0
        self.commits = 0
        self.cursor_obj = FakeCursor(rows=rows)

    def cursor(self):
        return self.cursor_obj

    def commit(self):
        self.commits += 1

    def close(self):
        self.closed = 1


class FakeEmbedder:
    def __init__(self, dim: int = 8):
        self.embedding_dim = dim

    def encode(self, texts, show_progress=False):
        if isinstance(texts, str):
            vec = np.zeros(self.embedding_dim, dtype=np.float32)
            vec[0] = 1.0
            for idx, ch in enumerate(texts.encode("utf-8")):
                vec[(idx + 1) % self.embedding_dim] += (ch % 13) / 100.0
            return vec
        return np.vstack([self.encode(t) for t in texts])


def test_init_db_sql_fixes_mlflow_and_dynamic_vector_dim():
    sql = (Path(__file__).parent.parent / "scripts" / "init_db.sql").read_text(encoding="utf-8")
    assert "CREATE DATABASE IF NOT EXISTS" not in sql
    assert "WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'mlflow')\\gexec" in sql
    assert "vector(768)" not in sql
    assert "owner_id TEXT" in sql
    assert "tenant_id TEXT" in sql


def test_postgres_vector_store_config_and_parameterized_tenant_queries(monkeypatch):
    monkeypatch.setenv("POSTGRES_HOST", "db.internal")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("POSTGRES_DB", "enterprise_rag")
    monkeypatch.setenv("POSTGRES_USER", "rag_svc")
    monkeypatch.setenv("POSTGRES_PASSWORD", "s3cr3t")

    store = PostgresVectorStore(embedding_dim=384, index_type="hnsw")
    assert store.connection_string == "postgresql://rag_svc:s3cr3t@db.internal:5433/enterprise_rag"
    assert store.embedding_dim == 384

    with pytest.raises(ValueError):
        PostgresVectorStore(table_name="bad-table; DROP TABLE users;")

    fake_conn = FakeConnection(
        rows=[("c1", "alpha revenue", {"owner_id": "alice", "tenant_id": "alice"}, 0.91)]
    )
    store.conn = fake_conn
    store.initialize()

    alter_statements = [
        q for q, _ in fake_conn.cursor_obj.executed if "ALTER COLUMN embedding" in q
    ]
    assert any("vector(384)" in stmt for stmt in alter_statements)

    results = store.search(
        np.ones(384, dtype=np.float32),
        top_k=3,
        filter_metadata={"owner_id": "alice", "tenant_id": "alice", "content_type": "table"},
    )
    assert len(results) == 1
    search_sql, search_params = fake_conn.cursor_obj.executed[-1]
    assert "owner_id = %s" in search_sql
    assert "tenant_id = %s" in search_sql
    assert "metadata @> %s::jsonb" in search_sql
    assert "alice" in search_params


def test_create_vector_store_factory(monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "faiss")
    monkeypatch.setenv("USE_FAISS", "false")
    faiss_store = create_vector_store(embedding_dim=16, index_type="flat")
    assert isinstance(faiss_store, FAISSVectorStore)

    monkeypatch.setenv("VECTOR_STORE_BACKEND", "postgres")
    pg_store = create_vector_store(embedding_dim=384)
    assert isinstance(pg_store, PostgresVectorStore)
    assert pg_store.embedding_dim == 384


def test_hybrid_retrieval_and_cache_enforce_tenant_isolation():
    embedder = FakeEmbedder(dim=8)
    store = FAISSVectorStore(embedding_dim=8, index_type="flat")

    doc_a = Document(
        id="t1:alice:1",
        text="Alice confidential revenue forecast is 42 million.",
        embedding=embedder.encode("Alice confidential revenue forecast is 42 million."),
        metadata={"owner_id": "alice", "tenant_id": "t1", "document_id": "doc_a"},
    )
    doc_b = Document(
        id="t2:bob:1",
        text="Bob confidential revenue forecast is 99 million.",
        embedding=embedder.encode("Bob confidential revenue forecast is 99 million."),
        metadata={"owner_id": "bob", "tenant_id": "t2", "document_id": "doc_b"},
    )
    store.add_documents([doc_a, doc_b])

    dense = DenseRetriever(vector_store=store, embedder=embedder)
    sparse = SparseRetriever(documents=[doc_a, doc_b])
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)

    alice_filter = {"owner_id": "alice", "tenant_id": "t1"}
    bob_filter = {"owner_id": "bob", "tenant_id": "t2"}

    alice_results = hybrid.retrieve("revenue forecast", top_k=5, filter_metadata=alice_filter)
    bob_results = hybrid.retrieve("revenue forecast", top_k=5, filter_metadata=bob_filter)

    assert [r.document.id for r in alice_results] == ["t1:alice:1"]
    assert [r.document.id for r in bob_results] == ["t2:bob:1"]

    # Cache must stay isolated per filter_metadata as well.
    rag_cache = cache.RAGCache(backend=cache.InMemoryCache())
    pipeline = RAGPipeline(retriever=hybrid, enable_reranking=False)
    pipeline.cache = rag_cache
    pipeline._generate = lambda prompt: "stubbed answer"

    resp_alice = pipeline.query("revenue forecast", top_k=5, filter_metadata=alice_filter)
    resp_bob = pipeline.query("revenue forecast", top_k=5, filter_metadata=bob_filter)

    assert [c.source_id for c in resp_alice.citations] == ["t1:alice:1"]
    assert [c.source_id for c in resp_bob.citations] == ["t2:bob:1"]


def test_api_tenant_isolation_and_api_prefix(monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "faiss")
    monkeypatch.setenv("AUTO_INIT_ON_STARTUP", "false")
    monkeypatch.setattr(auth, "_auth", None)
    monkeypatch.setattr(auth, "_rate_limiter", None)
    monkeypatch.setattr(server, "vector_store", None)
    monkeypatch.setattr(server, "rag_pipeline", None)
    monkeypatch.setattr(server, "embedder", None)

    jwt_auth = auth.get_auth()
    user_a = jwt_auth.create_user("alice", "alice@example.com", tenant_id="tenant_a")
    user_b = jwt_auth.create_user("bob", "bob@example.com", tenant_id="tenant_b")

    monkeypatch.setattr(server, "CustomEmbedder", lambda: FakeEmbedder(dim=8))
    monkeypatch.setattr(
        server,
        "_extract_upload_text",
        lambda path, filename: [
            (
                f"Content from {filename}: quarterly revenue summary.",
                {"page_number": 1, "content_type": "text"},
            )
        ],
    )
    monkeypatch.setattr(
        server,
        "create_vector_store",
        lambda embedding_dim, **kwargs: FAISSVectorStore(
            embedding_dim=embedding_dim, index_type="flat"
        ),
    )

    client = TestClient(server.app)

    # /api prefix works alongside root endpoints
    assert client.get("/api/health").status_code == 200

    res_a = client.post(
        "/ingest/upload",
        headers={"X-API-Key": user_a.api_key},
        files=[("files", ("alice_report.pdf", b"%PDF-1.7 alice", "application/pdf"))],
    )
    assert res_a.status_code == 200
    assert res_a.json()["chunks_created"] >= 1

    res_b = client.post(
        "/api/ingest/upload",
        headers={"X-API-Key": user_b.api_key},
        files=[("files", ("bob_report.pdf", b"%PDF-1.7 bob", "application/pdf"))],
    )
    assert res_b.status_code == 200
    assert res_b.json()["chunks_created"] >= 1

    docs_a = client.get("/documents", headers={"X-API-Key": user_a.api_key}).json()["documents"]
    docs_b = client.get("/api/documents", headers={"X-API-Key": user_b.api_key}).json()["documents"]
    assert [d["source_file"] for d in docs_a] == ["alice_report.pdf"]
    assert [d["source_file"] for d in docs_b] == ["bob_report.pdf"]

    # Disable reranking and stub generation so /query runs cleanly offline
    server.rag_pipeline.enable_reranking = False
    server.rag_pipeline._generate = lambda prompt: "grounded response"

    q_a = client.post(
        "/query",
        headers={"X-API-Key": user_a.api_key},
        json={"question": "quarterly revenue", "top_k": 5},
    )
    assert q_a.status_code == 200
    assert all(s["source_file"] == "alice_report.pdf" for s in q_a.json()["sources"])

    # Bob cannot delete Alice's document
    alice_doc_id = docs_a[0]["document_id"]
    del_forbidden = client.delete(
        f"/documents/{alice_doc_id}", headers={"X-API-Key": user_b.api_key}
    )
    assert del_forbidden.status_code == 404

    del_ok = client.delete(f"/documents/{alice_doc_id}", headers={"X-API-Key": user_a.api_key})
    assert del_ok.status_code == 200


def test_gradio_ui_uses_fastapi_http_and_supports_images(monkeypatch, tmp_path):
    source = Path(web_app.__file__).read_text(encoding="utf-8")
    assert "FAISSVectorStore" not in source
    assert "RAGPipeline" not in source
    assert {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}.issubset(
        set(web_app.SUPPORTED_UPLOAD_EXTENSIONS)
    )

    calls = []

    class FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/ingest/upload"):
            return FakeResp(
                200, {"status": "success", "chunks_created": 3, "files_processed": ["chart.png"]}
            )
        if url.endswith("/query"):
            return FakeResp(
                200,
                {
                    "answer": "Revenue grew 18%.",
                    "sources": [{"source_file": "chart.png", "page": 1, "text": "18% growth"}],
                },
            )
        return FakeResp(200, {"message": "Initialized"})

    monkeypatch.setenv("RAG_API_URL", "http://api.test:8000")
    monkeypatch.setattr(web_app.requests, "post", fake_post)

    img = tmp_path / "chart.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    upload_msg = web_app.ingest_documents([types.SimpleNamespace(name=str(img))], api_key="secret")
    assert "[OK]" in upload_msg
    assert calls[0][0] == "http://api.test:8000/ingest/upload"
    assert calls[0][1]["headers"] == {"X-API-Key": "secret"}

    answer = web_app.query_rag("What was revenue growth?", [], top_k=3, api_key="secret")
    assert "Revenue grew 18%." in answer
    assert "chart.png" in answer


def test_cli_serve_and_k8s_and_redis_rate_limiter(monkeypatch):
    invoked = {}

    fake_uvicorn = types.SimpleNamespace(
        run=lambda app_path, host, port, reload, workers: invoked.update(
            {"app": app_path, "host": host, "port": port, "reload": reload, "workers": workers}
        )
    )
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)

    args = types.SimpleNamespace(host="127.0.0.1", port=9000, reload=False, workers=2)
    cli_main.cmd_serve(args)
    assert invoked == {
        "app": "src.api.server:app",
        "host": "127.0.0.1",
        "port": 9000,
        "reload": False,
        "workers": 2,
    }

    # RedisRateLimiter fallback works cleanly without Redis
    limiter = auth.RedisRateLimiter(requests_per_minute=2, requests_per_hour=5, host="")
    assert limiter.is_allowed("u1") is True
    assert limiter.is_allowed("u1") is True
    assert limiter.is_allowed("u1") is False

    # Kubernetes manifest routing and lightweight web container
    k8s_yaml = (Path(__file__).parent.parent / "k8s" / "deployment.yaml").read_text(
        encoding="utf-8"
    )
    assert "nginx.ingress.kubernetes.io/rewrite-target: /$2" in k8s_yaml
    assert "path: /api(/|$)(.*)" in k8s_yaml
    assert 'value: "http://rag-api:8000"' in k8s_yaml
