"""
Benchmark all 6 retrieval experiments on a single shared question set:
1. Dense-only
2. BM25-only
3. Dense + BM25 (Hybrid RRF)
4. Hybrid + Cross-Encoder Reranking
5. Hybrid + Reranking + Query Expansion
6. Hybrid + Reranking + HyDE
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.benchmarking import RAGBenchmark
from src.retrieval import (
    CrossEncoderReranker,
    DenseRetriever,
    Document,
    FAISSVectorStore,
    HybridRetriever,
    SparseRetriever,
)
from src.retrieval.query_expansion import HyDEExpander, QueryExpander


class HashingFallbackEmbedder:
    """Deterministic offline embedding model when sentence-transformers isn't cached."""

    def __init__(self, dim: int = 512):
        self.embedding_dim = dim

    def encode(self, texts, show_progress: bool = False):
        if isinstance(texts, str):
            vec = np.zeros(self.embedding_dim, dtype=np.float32)
            for token in re.findall(r"[a-z0-9]+", texts.lower()):
                idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.embedding_dim
                vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            return vec / norm if norm > 0 else vec
        return np.vstack([self.encode(t) for t in texts])


class RerankedRetriever:
    def __init__(self, base, reranker=None, candidate_k: int = 20):
        self.base = base
        self.reranker = reranker
        self.candidate_k = candidate_k

    def retrieve(self, query: str, top_k: int = 5):
        candidates = self.base.retrieve(query, top_k=max(top_k, self.candidate_k))
        if self.reranker is None:
            return candidates[:top_k]
        try:
            return self.reranker.rerank_search_results(query, candidates, top_k=top_k)
        except Exception:
            return candidates[:top_k]


class ExpandedRetriever:
    """Wraps a base retriever with multi-query expansion or HyDE + RRF fusion."""

    def __init__(self, base, mode: str = "query_expansion", rrf_k: int = 60):
        self.base = base
        self.mode = mode
        self.rrf_k = rrf_k
        self.expander = QueryExpander(use_llm=False)
        self.hyde = HyDEExpander()

    def retrieve(self, query: str, top_k: int = 5):
        variants = [query]
        if self.mode == "query_expansion":
            variants.extend(self.expander.expand(query, num_expansions=2)[1:])
        elif self.mode == "hyde":
            hyp = self.hyde.generate_hypothetical(query)
            if hyp:
                variants.append(hyp)

        by_id = {}
        scores: Dict[str, float] = {}
        for variant in dict.fromkeys(variants):
            for rank, res in enumerate(self.base.retrieve(variant, top_k=max(top_k, 10)), 1):
                doc_id = res.document.id
                by_id[doc_id] = res
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)

        fused = sorted(by_id.values(), key=lambda r: scores[r.document.id], reverse=True)
        for rank, res in enumerate(fused):
            res.rank = rank
            res.score = scores[res.document.id]
        return fused[:top_k]


def _load_store_from_corpus(corpus_path: Path, embedder) -> FAISSVectorStore:
    rows = json.loads(corpus_path.read_text(encoding="utf-8"))
    texts = [f"{r['section']}\n{r['text']}" if r.get("section") else r["text"] for r in rows]
    embeddings = embedder.encode(texts)
    store = FAISSVectorStore(embedding_dim=embedder.embedding_dim, index_type="flat")
    docs = [
        Document(
            id=r["chunk_id"],
            text=texts[i],
            embedding=embeddings[i],
            metadata={
                "document_id": r["document_id"],
                "source_file": r["source_file"],
                "page_number": r["page_number"],
                "section": r.get("section", ""),
                "content_type": r.get("content_type", "text"),
            },
        )
        for i, r in enumerate(rows)
    ]
    store.add_documents(docs)
    return store


def run_six_experiments(
    queries: List[Dict],
    store: FAISSVectorStore,
    embedder,
    reranker=None,
    top_k: int = 5,
) -> Dict:
    documents = store.get_all_documents()
    dense = DenseRetriever(store, embedder)
    sparse = SparseRetriever(documents)
    hybrid = HybridRetriever(dense, sparse)
    reranked = RerankedRetriever(hybrid, reranker=reranker)
    exp_reranked = ExpandedRetriever(reranked, mode="query_expansion")
    hyde_reranked = ExpandedRetriever(reranked, mode="hyde")

    experiments = {
        "exp1_dense_only": dense,
        "exp2_bm25_only": sparse,
        "exp3_dense_plus_bm25": hybrid,
        "exp4_hybrid_plus_reranker": reranked,
        "exp5_hybrid_reranked_query_expansion": exp_reranked,
        "exp6_hybrid_reranked_hyde": hyde_reranked,
    }
    benchmark = RAGBenchmark(None)
    results = benchmark.benchmark_retrievers(queries, experiments, top_k=top_k)
    results["before_after_reranking"] = benchmark.compare_before_after(
        results["exp3_dense_plus_bm25"], results["exp4_hybrid_plus_reranker"]
    )
    return results


def main(
    queries_path: str,
    output_path: str,
    index_path: Optional[str] = None,
    corpus_path: Optional[str] = None,
    offline_embedder: bool = False,
    top_k: int = 5,
):
    if offline_embedder:
        embedder = HashingFallbackEmbedder()
        reranker = None
    else:
        from src.embeddings import CustomEmbedder

        embedder = CustomEmbedder()
        reranker = CrossEncoderReranker()

    if index_path:
        store = FAISSVectorStore(embedding_dim=embedder.embedding_dim)
        store.load(index_path)
    elif corpus_path:
        store = _load_store_from_corpus(Path(corpus_path), embedder)
    else:
        raise ValueError("Provide either --index or --corpus")

    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    results = run_six_experiments(queries, store, embedder, reranker=reranker, top_k=top_k)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_rows = {k: v for k, v in results.items() if isinstance(v, dict) and "recall_at_k" in v}
    if csv_rows:
        metric_cols = [c for c in next(iter(csv_rows.values())).keys() if c != "failures"]
        with destination.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["experiment", *metric_cols])
            writer.writeheader()
            for exp_name, values in csv_rows.items():
                writer.writerow({"experiment": exp_name, **{k: values[k] for k in metric_cols}})

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 6 retrieval benchmark experiments")
    parser.add_argument("--index", default=None, help="Persisted FAISS index path")
    parser.add_argument(
        "--corpus",
        default="data/evaluation/benchmark_corpus.json",
        help="JSON corpus path when --index is not used",
    )
    parser.add_argument("--queries", default="data/evaluation/ragas_dataset.json")
    parser.add_argument("--output", default="artifacts/evaluation/retrieval_benchmark.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--offline-embedder",
        action="store_true",
        help="Use deterministic offline hashing embeddings instead of downloading HF models",
    )
    args = parser.parse_args()
    main(
        args.queries,
        args.output,
        index_path=args.index,
        corpus_path=args.corpus,
        offline_embedder=args.offline_embedder,
        top_k=args.top_k,
    )
