import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.metrics import RetrievalMetrics
from src.retrieval.agentic_workflow import AgenticRAGWorkflow
import src.retrieval.agentic_workflow as workflow_module


def test_retrieval_metrics_are_distinct():
    metrics = RetrievalMetrics(k_values=[3])
    result = metrics.evaluate(["a", "x", "b"], ["a", "b", "c"])
    assert result["precision@3"].value == 2 / 3
    assert result["recall@3"].value == 2 / 3
    assert result["hit_rate@3"].value == 1.0
    assert result["mrr@3"].value == 1.0


def test_agentic_document_route_reuses_retriever():
    class Retriever:
        def __init__(self):
            self.calls = 0

        def retrieve(self, query):
            self.calls += 1
            return []

    retriever = Retriever()
    workflow = AgenticRAGWorkflow(retriever=retriever, enable_web_search=False)
    state = workflow.invoke("What does the uploaded document say?")
    assert state["route"] == "documents"
    assert retriever.calls == 1
    assert "enough information" in state["answer"]


def test_agentic_web_route_uses_content_and_skips_documents(monkeypatch):
    class Retriever:
        def __init__(self):
            self.calls = 0

        def retrieve(self, query):
            self.calls += 1
            return []

    monkeypatch.setattr(
        workflow_module,
        "web_search",
        lambda query: [
            {"title": "Source", "url": "https://example.test", "content": "Actual evidence"}
        ],
    )
    retriever = Retriever()
    state = AgenticRAGWorkflow(retriever=retriever, enable_web_search=True).invoke(
        "What is the latest news?"
    )
    assert state["route"] == "web"
    assert retriever.calls == 0
    assert "Actual evidence" in state["answer"]


def test_document_default_routing_does_not_use_keyword_web_heuristics():
    class Retriever:
        def retrieve(self, query):
            return []

    workflow = AgenticRAGWorkflow(retriever=Retriever())
    assert workflow.invoke("Who is the author of this report?")["route"] == "documents"
    assert workflow.invoke("What is the price stated in the contract?")["route"] == "documents"
