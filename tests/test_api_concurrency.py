import asyncio
import time

import pytest

from src.api import server
from src.retrieval.rag_pipeline import RAGResponse


@pytest.mark.anyio
async def test_query_endpoint_does_not_block_event_loop(monkeypatch):
    class SlowPipeline:
        model_name = "fake"

        def query(self, question, top_k=5):
            time.sleep(0.15)
            return RAGResponse(query=question, answer=question)

    monkeypatch.setattr(server, "rag_pipeline", SlowPipeline())
    started = time.perf_counter()
    await asyncio.gather(
        server.query(server.QueryRequest(question="one")),
        server.query(server.QueryRequest(question="two")),
    )
    elapsed = time.perf_counter() - started
    assert elapsed < 0.27
