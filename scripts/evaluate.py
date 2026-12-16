"""Run the reproducible offline evaluation report.

Official RAGAS evaluation requires a configured pipeline and evaluator model;
this command intentionally labels its no-model output as an offline proxy.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.ragas_evaluation import evaluate_ragas, load_ragas_dataset


def main(dataset_path: str, output_path: str, index_path: str = ""):
    samples = load_ragas_dataset(dataset_path)
    pipeline = None
    if index_path:
        from src.embeddings import CustomEmbedder
        from src.retrieval import (
            DenseRetriever,
            FAISSVectorStore,
            HybridRetriever,
            RAGPipeline,
            SparseRetriever,
        )

        embedder = CustomEmbedder()
        store = FAISSVectorStore(embedding_dim=embedder.embedding_dim)
        store.load(index_path)
        documents = store.get_all_documents()
        pipeline = RAGPipeline(
            retriever=HybridRetriever(
                DenseRetriever(store, embedder),
                SparseRetriever(documents),
            )
        )
    report = {
        "dataset": str(dataset_path),
        "num_samples": len(samples),
        "evaluation": evaluate_ragas(samples, pipeline=pipeline),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/evaluation/ragas_dataset.json")
    parser.add_argument("--output", default="artifacts/evaluation/offline_proxy.json")
    parser.add_argument(
        "--index", default="", help="Optional persisted FAISS index for real pipeline evaluation"
    )
    args = parser.parse_args()
    main(args.dataset, args.output, args.index)
