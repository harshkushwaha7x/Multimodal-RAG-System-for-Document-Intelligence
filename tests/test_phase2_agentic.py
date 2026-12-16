"""Phase 2 tests: multi-provider LLM abstraction, LangGraph ReAct agent, memory, and SSE."""

import json
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api import auth, server
from src.llm import (
    GroqProvider,
    LLMProvider,
    LLMProviderChain,
    LLMResponse,
    LLMUsage,
    OllamaProvider,
    OpenAICompatibleProvider,
    OpenRouterProvider,
    create_llm_provider,
)
from src.retrieval.agentic_workflow import AgenticRAGWorkflow, DOCUMENT_ONLY_POLICY
from src.retrieval.hybrid_search import DenseRetriever, HybridRetriever, SparseRetriever
from src.retrieval.memory import ConversationManager
from src.retrieval.rag_pipeline import RAGPipeline
from src.retrieval.vector_db import Document, FAISSVectorStore
from src.web import app as web_app


class FakeEmbedder:
    def __init__(self, dim: int = 8):
        self.embedding_dim = dim

    def encode(self, texts, show_progress=False):
        if isinstance(texts, str):
            vec = np.zeros(self.embedding_dim, dtype=np.float32)
            vec[0] = 1.0
            for idx, ch in enumerate(texts.encode("utf-8")):
                vec[(idx + 1) % self.embedding_dim] += (ch % 17) / 100.0
            return vec
        return np.vstack([self.encode(t) for t in texts])


class FakeToolCallingChatModel:
    """Minimal LangChain-compatible chat model stub supporting bind_tools()."""

    model_name = "fake-react-model"

    def __init__(self, scripted_responses):
        self.scripted = list(scripted_responses)
        self.calls = 0
        self.bound_tool_names = []

    def bind_tools(self, tools):
        self.bound_tool_names = [t.name for t in tools]
        outer = self

        class _Bound:
            def invoke(self_inner, messages):
                return outer.invoke(messages)

        return _Bound()

    def invoke(self, messages):
        idx = min(self.calls, len(self.scripted) - 1)
        self.calls += 1
        resp = self.scripted[idx]
        return resp(messages) if callable(resp) else resp


class ScriptedProvider(LLMProvider):
    provider_name = "scripted"

    def __init__(self, chat_model=None, text="Provider answer", tokens=("Provider ", "answer")):
        super().__init__(model="scripted-llm")
        self._chat_model = chat_model
        self._text = text
        self._tokens = list(tokens)

    def generate(self, prompt, system_prompt=None, temperature=None, max_tokens=None):
        return LLMResponse(
            text=self._text,
            provider=self.provider_name,
            model=self.model,
            usage=LLMUsage(prompt_tokens=12, completion_tokens=8, total_tokens=20),
            latency_ms=5.0,
        )

    def stream(self, prompt, system_prompt=None, temperature=None, max_tokens=None):
        for tok in self._tokens:
            yield tok

    def get_chat_model(self, temperature=None, max_tokens=None):
        return self._chat_model


def test_llm_providers_config_streaming_and_fallback(monkeypatch):
    groq = GroqProvider(model="llama-3.1-8b-instant", api_key="gsk-test")
    assert groq._endpoint() == "https://api.groq.com/openai/v1/chat/completions"

    openrouter = OpenRouterProvider(model="openai/gpt-4o-mini", api_key="or-test")
    assert openrouter._endpoint() == "https://openrouter.ai/api/v1/chat/completions"

    ollama = OllamaProvider(model="qwen2:1.5b", base_url="http://ollama:11434")
    assert ollama._endpoint() == "http://ollama:11434/v1/chat/completions"

    class FakeResp:
        def __init__(self, json_data=None, lines=None):
            self._json = json_data
            self._lines = lines or []

        def raise_for_status(self):
            return None

        def json(self):
            return self._json

        def iter_lines(self, decode_unicode=True):
            return iter(self._lines)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "src.llm.providers.requests.post",
        lambda *args, **kwargs: FakeResp(
            json_data={
                "model": "llama-3.1-8b-instant",
                "choices": [{"message": {"content": "Hello from Groq"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            }
        ),
    )
    res = groq.generate("hi")
    assert res.text == "Hello from Groq"
    assert res.provider == "groq"
    assert res.usage.total_tokens == 150
    assert res.usage.estimated_cost_usd > 0

    monkeypatch.setattr(
        "src.llm.providers.requests.post",
        lambda *args, **kwargs: FakeResp(
            lines=[
                'data: {"choices":[{"delta":{"content":"Hel"}}]}',
                'data: {"choices":[{"delta":{"content":"lo"}}]}',
                "data: [DONE]",
            ]
        ),
    )
    assert "".join(groq.stream("hi")) == "Hello"

    # Fallback chain switches to secondary provider when primary fails
    failing = OpenAICompatibleProvider(model="bad", api_key="")
    backup = ScriptedProvider(text="Recovered by backup")
    chain = LLMProviderChain([failing, backup])
    assert chain.generate("hello").text == "Recovered by backup"

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "ollama")
    built = create_llm_provider()
    assert isinstance(built, LLMProviderChain)


def test_react_agent_executes_tools_enforces_doc_only_and_limits_loops():
    embedder = FakeEmbedder(dim=8)
    store = FAISSVectorStore(embedding_dim=8, index_type="flat")
    alice_doc = Document(
        id="t1:alice:1",
        text="Q3 revenue was 18 million dollars on page 4.",
        embedding=embedder.encode("Q3 revenue was 18 million dollars on page 4."),
        metadata={
            "owner_id": "alice",
            "tenant_id": "t1",
            "document_id": "doc_alice",
            "source_file": "alice_q3.pdf",
            "page_number": 4,
            "content_type": "table",
        },
    )
    bob_doc = Document(
        id="t2:bob:1",
        text="Bob secret revenue was 999 million dollars.",
        embedding=embedder.encode("Bob secret revenue was 999 million dollars."),
        metadata={
            "owner_id": "bob",
            "tenant_id": "t2",
            "document_id": "doc_bob",
            "source_file": "bob_q3.pdf",
            "page_number": 1,
            "content_type": "text",
        },
    )
    store.add_documents([alice_doc, bob_doc])

    dense = DenseRetriever(vector_store=store, embedder=embedder)
    sparse = SparseRetriever(documents=[alice_doc, bob_doc])
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)

    chat_model = FakeToolCallingChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_documents",
                        "args": {"query": "Q3 revenue", "top_k": 3},
                        "id": "call_1",
                    },
                    {
                        "name": "verify_citations",
                        "args": {
                            "citations": [
                                {"document_id": "doc_alice", "page_number": 4},
                                {"document_id": "doc_bob", "page_number": 1},
                            ]
                        },
                        "id": "call_2",
                    },
                ],
            ),
            lambda msgs: AIMessage(
                content="Alice Q3 revenue was 18 million dollars [doc_alice p.4]."
            ),
        ]
    )

    workflow = AgenticRAGWorkflow(
        retriever=hybrid,
        vector_store=store,
        filter_metadata={"owner_id": "alice", "tenant_id": "t1"},
        enable_web_search=False,
        chat_model=chat_model,
        max_tool_calls=5,
    )

    assert "search_web" not in chat_model.bound_tool_names
    assert "read_webpage" not in chat_model.bound_tool_names
    assert {
        "retrieve_documents",
        "compare_documents",
        "extract_tables",
        "verify_citations",
    }.issubset(set(chat_model.bound_tool_names))
    assert DOCUMENT_ONLY_POLICY == workflow._system_prompt()

    state = workflow.invoke("What was Q3 revenue?")
    assert state["route"] == "react"
    assert "18 million" in state["answer"]
    assert [tc["tool"] for tc in state["tool_calls_made"]] == [
        "retrieve_documents",
        "verify_citations",
    ]
    # Tenant isolation inside verify_citations: doc_alice valid, doc_bob invalid for Alice
    tool_msgs = [m for m in state["messages"] if getattr(m, "name", None) == "verify_citations"]
    verify_payload = json.loads(tool_msgs[0].content)["verified_citations"]
    assert verify_payload[0]["valid"] is True
    assert verify_payload[1]["valid"] is False

    # Infinite tool-call loop is capped by max_tool_calls
    looping_model = FakeToolCallingChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "retrieve_documents", "args": {"query": "x"}, "id": "c1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "retrieve_documents", "args": {"query": "y"}, "id": "c2"}],
            ),
            AIMessage(content="Stopped cleanly at budget."),
        ]
    )
    capped = AgenticRAGWorkflow(
        retriever=hybrid,
        vector_store=store,
        filter_metadata={"owner_id": "alice", "tenant_id": "t1"},
        chat_model=looping_model,
        max_tool_calls=1,
    )
    capped_state = capped.invoke("loop test")
    assert capped_state["tool_call_count"] == 1


def test_react_tool_timeout_and_web_tool_binding():
    class SlowRetriever:
        def retrieve(self, query, top_k=5, filter_metadata=None):
            time.sleep(0.3)
            return []

    chat_model = FakeToolCallingChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "retrieve_documents", "args": {"query": "slow"}, "id": "call_slow"}
                ],
            ),
            AIMessage(content="Handled timeout gracefully."),
        ]
    )
    workflow = AgenticRAGWorkflow(
        retriever=SlowRetriever(),
        enable_web_search=True,
        chat_model=chat_model,
        tool_timeout_seconds=0.05,
    )
    assert "search_web" in chat_model.bound_tool_names
    assert "read_webpage" in chat_model.bound_tool_names

    state = workflow.invoke("slow query")
    assert state["tool_calls_made"][0]["status"] == "timeout"
    assert state["answer"] == "Handled timeout gracefully."


def test_persistent_conversation_memory_survives_restart_and_isolates_users(tmp_path):
    db_file = tmp_path / "checkpoints.db"
    mgr1 = ConversationManager(db_path=db_file)
    tid = mgr1.ensure_thread("alice", "tenant_a", title="Q3 Review")

    chat_model = FakeToolCallingChatModel([AIMessage(content="Turn 1 answer.")])
    wf1 = AgenticRAGWorkflow(chat_model=chat_model, checkpointer=mgr1.checkpointer)
    wf1.invoke("First question", thread_id=tid)
    mgr1.record_turn(tid, "alice", "tenant_a", "First question", "Turn 1 answer.")
    mgr1.close()

    # Simulate restart by creating a new ConversationManager on the same SQLite DB
    mgr2 = ConversationManager(db_path=db_file)
    threads = mgr2.list_threads("alice", "tenant_a")
    assert len(threads) == 1
    assert threads[0].thread_id == tid
    assert threads[0].message_count == 2

    msgs = mgr2.get_messages(tid, "alice", "tenant_a")
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["content"] == "Turn 1 answer."

    # LangGraph checkpoint survives restart too
    saved_cp = mgr2.checkpointer.get({"configurable": {"thread_id": tid}})
    assert saved_cp is not None

    # Cross-user access is denied
    with pytest.raises(PermissionError):
        mgr2.get_messages(tid, "bob", "tenant_b")
    with pytest.raises(PermissionError):
        mgr2.ensure_thread("bob", "tenant_b", thread_id=tid)
    mgr2.close()


def test_fastapi_sse_streaming_and_conversation_endpoints(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "faiss")
    monkeypatch.setenv("AUTO_INIT_ON_STARTUP", "false")
    monkeypatch.setattr(auth, "_auth", None)
    monkeypatch.setattr(auth, "_rate_limiter", None)

    conv_mgr = ConversationManager(db_path=tmp_path / "api_conv.db")
    monkeypatch.setattr("src.retrieval.memory._conversation_manager", conv_mgr)

    jwt_auth = auth.get_auth()
    user_a = jwt_auth.create_user("alice", "alice@example.com", tenant_id="tenant_a")
    user_b = jwt_auth.create_user("bob", "bob@example.com", tenant_id="tenant_b")

    embedder = FakeEmbedder(dim=8)
    store = FAISSVectorStore(embedding_dim=8, index_type="flat")
    store.add_documents(
        [
            Document(
                id="tenant_a:alice:1",
                text="Alice annual report shows 22% profit margin.",
                embedding=embedder.encode("Alice annual report shows 22% profit margin."),
                metadata={
                    "owner_id": user_a.user_id,
                    "tenant_id": "tenant_a",
                    "document_id": "doc_a",
                    "source_file": "alice.pdf",
                    "page_number": 2,
                },
            )
        ]
    )
    dense = DenseRetriever(vector_store=store, embedder=embedder)
    sparse = SparseRetriever(documents=store.get_all_documents())
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)

    chat_model = FakeToolCallingChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_documents",
                        "args": {"query": "profit margin"},
                        "id": "call_pm",
                    }
                ],
            ),
            AIMessage(content="Profit margin is 22%."),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_documents",
                        "args": {"query": "profit margin"},
                        "id": "call_pm2",
                    }
                ],
            ),
            AIMessage(content="Still 22% in Alice's report."),
        ]
    )
    provider = ScriptedProvider(
        chat_model=chat_model, text="Profit margin is 22%.", tokens=("Profit ", "margin ", "22%.")
    )
    pipeline = RAGPipeline(
        retriever=hybrid,
        model_name="scripted-llm",
        enable_reranking=False,
        llm_provider=provider,
    )

    monkeypatch.setattr(server, "embedder", embedder)
    monkeypatch.setattr(server, "vector_store", store)
    monkeypatch.setattr(server, "rag_pipeline", pipeline)

    client = TestClient(server.app)

    # 1. Standard SSE streaming
    with client.stream(
        "POST",
        "/query/stream",
        headers={"X-API-Key": user_a.api_key},
        json={"question": "profit margin", "top_k": 3},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: sources" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "Profit margin 22%." in body

    # 2. Agentic SSE streaming with persistent thread
    with client.stream(
        "POST",
        "/query/agentic/stream",
        headers={"X-API-Key": user_a.api_key},
        json={"question": "What is the profit margin?"},
    ) as resp:
        assert resp.status_code == 200
        agent_body = "".join(resp.iter_text())
    assert "event: thread" in agent_body
    assert "event: tool_start" in agent_body
    assert "event: tool_end" in agent_body
    assert "Profit margin is 22%." in agent_body

    # 3. Conversation listing, resumption, and cross-tenant isolation
    convs_a = client.get("/conversations", headers={"X-API-Key": user_a.api_key}).json()[
        "conversations"
    ]
    assert len(convs_a) == 1
    tid = convs_a[0]["thread_id"]

    follow_up = client.post(
        "/query/agentic",
        headers={"X-API-Key": user_a.api_key},
        json={"question": "Confirm again", "thread_id": tid},
    )
    assert follow_up.status_code == 200
    assert follow_up.json()["thread_id"] == tid

    history = client.get(f"/conversations/{tid}", headers={"X-API-Key": user_a.api_key}).json()
    assert len(history["messages"]) == 4

    assert (
        client.get(f"/conversations/{tid}", headers={"X-API-Key": user_b.api_key}).status_code
        == 403
    )
    assert (
        client.delete(f"/conversations/{tid}", headers={"X-API-Key": user_b.api_key}).status_code
        == 403
    )
    assert (
        client.delete(f"/conversations/{tid}", headers={"X-API-Key": user_a.api_key}).status_code
        == 200
    )
    conv_mgr.close()


def test_gradio_stream_query_rag_parses_sse(monkeypatch):
    sse_lines = [
        "event: thread",
        'data: {"thread_id": "thr-123"}',
        "",
        "event: tool_start",
        'data: {"tool": "retrieve_documents"}',
        "",
        "event: token",
        'data: {"content": "Hello "}',
        "",
        "event: token",
        'data: {"content": "world."}',
        "",
        "event: done",
        'data: {"answer": "Hello world.", "thread_id": "thr-123", "sources": [{"source_file": "doc.pdf", "page": 1, "text": "snippet"}]}',
        "",
    ]

    class FakeStreamResp:
        status_code = 200

        def iter_lines(self, decode_unicode=True):
            return iter(sse_lines)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setenv("RAG_API_URL", "http://api.test:8000")
    monkeypatch.setattr(web_app.requests, "post", lambda *a, **kw: FakeStreamResp())

    updates = list(web_app.stream_query_rag("Hi", top_k=3, api_key="k", use_agentic=True))
    assert updates[-1][1] == "thr-123"
    assert "Hello world." in updates[-1][0]
    assert "doc.pdf" in updates[-1][0]
