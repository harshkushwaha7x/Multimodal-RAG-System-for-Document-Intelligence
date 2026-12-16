import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.metrics import RetrievalMetrics
from src.retrieval.agentic_workflow import AgenticRAGWorkflow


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
