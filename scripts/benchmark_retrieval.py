"""Compare dense, BM25, hybrid and hybrid+rereanker retrieval."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.embeddings import CustomEmbedder
from src.evaluation.benchmarking import RAGBenchmark
from src.retrieval import (
    CrossEncoderReranker,
    DenseRetriever,
    FAISSVectorStore,
    HybridRetriever,
    SparseRetriever,
)


class RerankedRetriever:
    def __init__(self, base, reranker):
        self.base = base
        self.reranker = reranker

    def retrieve(self, query, top_k=5):
        candidates = self.base.retrieve(query, top_k=max(top_k, 20))
        return self.reranker.rerank_search_results(query, candidates, top_k=top_k)


def main(index_path, queries_path, output_path):
    embedder = CustomEmbedder()
    store = FAISSVectorStore(embedding_dim=embedder.embedding_dim)
    store.load(index_path)
    documents = store.get_all_documents()
    dense = DenseRetriever(store, embedder)
    sparse = SparseRetriever(documents)
    hybrid = HybridRetriever(dense, sparse)
    reranked = RerankedRetriever(hybrid, CrossEncoderReranker())
    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    results = RAGBenchmark(None).benchmark_retrievers(
        queries,
        {"dense": dense, "bm25": sparse, "hybrid_rrf": hybrid, "hybrid_rrf_reranked": reranked},
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, indent=2), encoding="utf-8")
    with destination.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", *next(iter(results.values())).keys()])
        writer.writeheader()
        for method, values in results.items():
            writer.writerow({"method": method, **values})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--output", default="artifacts/evaluation/retrieval_benchmark.json")
    args = parser.parse_args()
    main(args.index, args.queries, args.output)
