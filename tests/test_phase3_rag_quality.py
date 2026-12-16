"""Phase 3 tests: structure-aware chunking, citation verification, 100+ QA dataset, RAGAS & 6-experiment benchmark."""

import json
from pathlib import Path
import sys
import types

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.benchmark_retrieval import (
    HashingFallbackEmbedder,
    _load_store_from_corpus,
    run_six_experiments,
)
from src.evaluation.ragas_evaluation import evaluate_ragas, load_ragas_dataset
from src.llm import LLMProvider, LLMResponse, LLMUsage
from src.preprocessing import StructureAwareChunker
from src.retrieval import (
    ABSTENTION_MESSAGE,
    CitationVerifier,
    Document,
    SearchResult,
)
from src.retrieval.rag_pipeline import RAGPipeline


def test_structure_aware_chunker_headings_tables_and_parent_child():
    doc_text = """# Annual Report
## Financial Performance
Revenue increased by 18% in FY2025 due to strong enterprise cloud adoption. Operating margins expanded steadily across every region.

| Segment | FY2024 | FY2025 |
| --- | --- | --- |
| Cloud | 12.4M | 18.9M |
| Support | 3.1M | 4.2M |

## Risk Factors
Supply chain lead times remained elevated during Q1 and Q2.
"""
    chunker = StructureAwareChunker(
        chunk_size=180, chunk_overlap=20, min_chunk_size=20, max_chunk_size=300
    )
    chunks = chunker.chunk(
        doc_text, metadata={"document_id": "doc001", "source_file": "report.pdf", "page_number": 12}
    )

    assert len(chunks) >= 3
    table_chunks = [c for c in chunks if c.metadata.get("content_type") == "table"]
    assert len(table_chunks) == 1
    assert "| Cloud | 12.4M | 18.9M |" in table_chunks[0].text
    assert "| Support | 3.1M | 4.2M |" in table_chunks[0].text
    assert table_chunks[0].metadata["section"] == "Financial Performance"
    assert table_chunks[0].metadata["parent_section"] == "Annual Report"
    assert table_chunks[0].metadata["parent_id"].startswith("doc001_sec_")
    assert "parent_text" in table_chunks[0].metadata

    risk_chunks = [c for c in chunks if c.metadata.get("section") == "Risk Factors"]
    assert len(risk_chunks) == 1
    assert risk_chunks[0].metadata["parent_section"] == "Annual Report"


def test_citation_verifier_json_scope_correction_and_abstention():
    doc1 = Document(
        id="doc001_p12_c03",
        text="Revenue increased by 18% in FY2025 due to cloud expansion.",
        metadata={
            "document_id": "doc001",
            "source_file": "annual.pdf",
            "page_number": 12,
            "owner_id": "alice",
            "tenant_id": "t1",
        },
    )
    doc_other_tenant = Document(
        id="doc999_p1_c01",
        text="Bob secret revenue increased by 90%.",
        metadata={
            "document_id": "doc999",
            "source_file": "bob.pdf",
            "page_number": 1,
            "owner_id": "bob",
            "tenant_id": "t2",
        },
    )
    retrieved = [SearchResult(document=doc1, score=0.95, rank=0)]
    verifier = CitationVerifier()

    # Valid structured JSON citation passes all checks
    valid_json = json.dumps(
        {
            "answer": "Revenue increased by 18% in FY2025.",
            "citations": [
                {"document_id": "doc001", "page_number": 12, "chunk_id": "doc001_p12_c03"}
            ],
            "insufficient_evidence": False,
        }
    )
    report_ok = verifier.verify(
        valid_json, retrieved, filter_metadata={"owner_id": "alice", "tenant_id": "t1"}
    )
    assert report_ok.is_valid is True
    assert report_ok.insufficient_evidence is False
    assert len(report_ok.verified_citations) == 1
    assert report_ok.final_answer == "Revenue increased by 18% in FY2025."

    # Cross-tenant citation is rejected
    cross_tenant_json = json.dumps(
        {
            "answer": "Bob secret revenue increased by 90%.",
            "citations": [{"document_id": "doc999", "page_number": 1, "chunk_id": "doc999_p1_c01"}],
            "insufficient_evidence": False,
        }
    )
    report_cross = verifier.verify(
        cross_tenant_json,
        [SearchResult(document=doc_other_tenant, score=0.9, rank=0)],
        filter_metadata={"owner_id": "alice", "tenant_id": "t1"},
    )
    assert report_cross.is_valid is False
    assert report_cross.insufficient_evidence is True
    assert report_cross.final_answer == ABSTENTION_MESSAGE

    # Invalid [Source 99] triggers correction callback once
    corrected_report = verifier.verify(
        "Revenue grew 18% [Source 99].",
        retrieved,
        correction_fn=lambda _fb: "Revenue increased by 18% [Source 1].",
    )
    assert corrected_report.corrected is True
    assert corrected_report.is_valid is True
    assert len(corrected_report.verified_citations) == 1

    # RAGPipeline.query attaches citation_verification and handles abstention
    class FakeLLM(LLMProvider):
        provider_name = "fake"

        def __init__(self):
            super().__init__(model="fake-llm")

        def generate(self, prompt, system_prompt=None, temperature=None, max_tokens=None):
            return LLMResponse(
                text=json.dumps(
                    {
                        "answer": "Insufficient evidence.",
                        "citations": [],
                        "insufficient_evidence": True,
                    }
                ),
                provider="fake",
                model="fake-llm",
                usage=LLMUsage(10, 5, 15),
            )

        def stream(self, prompt, system_prompt=None, temperature=None, max_tokens=None):
            yield ""

        def get_chat_model(self, temperature=None, max_tokens=None):
            return None

    pipeline = RAGPipeline(enable_reranking=False, llm_provider=FakeLLM())
    resp = pipeline.query("Unknown metric?", retrieved_results=retrieved)
    assert resp.metadata["insufficient_evidence"] is True
    assert resp.citations == []


def test_benchmark_dataset_has_over_100_multi_type_examples():
    samples = load_ragas_dataset("data/evaluation/ragas_dataset.json")
    corpus = json.loads(Path("data/evaluation/benchmark_corpus.json").read_text(encoding="utf-8"))

    assert len(samples) >= 100
    assert len(corpus) >= 40

    categories = {s["category"] for s in samples}
    assert {
        "direct_factual",
        "table",
        "scanned_document",
        "image_based",
        "comparison",
        "multi_document",
        "no_answer",
    }.issubset(categories)
    for row in samples:
        assert "question" in row
        assert "reference_answer" in row
        assert "relevant_document_ids" in row
        assert "relevant_pages" in row
        assert "ground_truth_context" in row


def test_official_ragas_and_offline_proxy_and_six_retrieval_experiments(monkeypatch):
    samples = load_ragas_dataset("data/evaluation/ragas_dataset.json")

    # Offline proxy runs cleanly on all 112 samples
    proxy_report = evaluate_ragas(samples)
    assert proxy_report["evaluation_type"] == "offline_proxy"
    assert proxy_report["num_samples"] == len(samples)
    for metric in (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ):
        assert 0.0 <= proxy_report[metric] <= 1.0

    # Official RAGAS path executes with all 5 metrics when ragas/datasets are present
    fake_datasets = types.SimpleNamespace(
        Dataset=types.SimpleNamespace(from_list=lambda rows: rows)
    )
    fake_metrics = types.SimpleNamespace(
        faithfulness="f",
        answer_relevancy="ar",
        context_precision="cp",
        context_recall="cr",
        answer_correctness="ac",
    )
    fake_ragas = types.SimpleNamespace(
        evaluate=lambda dataset, **kwargs: {
            "faithfulness": 0.91,
            "answer_relevancy": 0.88,
            "context_precision": 0.85,
            "context_recall": 0.89,
            "answer_correctness": 0.86,
        }
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "ragas", fake_ragas)
    monkeypatch.setitem(sys.modules, "ragas.metrics", fake_metrics)

    class StubPipeline:
        def query(self, q):
            return types.SimpleNamespace(
                answer="Revenue was 14.2M.",
                citations=[
                    types.SimpleNamespace(text="Q1 revenue reached 14.2M.", text_snippet="")
                ],
                metadata={
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 10,
                        "estimated_cost_usd": 0.0001,
                    }
                },
            )

    official = evaluate_ragas(samples[:5], pipeline=StubPipeline())
    assert official["evaluation_type"] == "official_ragas"
    assert official["faithfulness"] == pytest.approx(0.91)
    assert official["answer_correctness"] == pytest.approx(0.86)
    assert official["token_usage"]["total_tokens"] == 150

    # 6-experiment retrieval benchmark on the same fixed dataset
    embedder = HashingFallbackEmbedder()
    store = _load_store_from_corpus(Path("data/evaluation/benchmark_corpus.json"), embedder)
    exp_results = run_six_experiments(samples, store, embedder, reranker=None, top_k=5)
    for exp_key in (
        "exp1_dense_only",
        "exp2_bm25_only",
        "exp3_dense_plus_bm25",
        "exp4_hybrid_plus_reranker",
        "exp5_hybrid_reranked_query_expansion",
        "exp6_hybrid_reranked_hyde",
    ):
        assert exp_key in exp_results
        assert exp_results[exp_key]["num_queries"] >= 100
        assert exp_results[exp_key]["recall_at_k"] > 0.5
    assert "before_after_reranking" in exp_results
