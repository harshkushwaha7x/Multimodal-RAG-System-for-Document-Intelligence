"""
Run reproducible RAGAS or offline-proxy evaluation on a fixed evaluation dataset.

Official RAGAS evaluation requires `ragas` + a configured evaluator LLM;
without them, the report explicitly labels results as `offline_proxy`.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.ragas_evaluation import evaluate_ragas, load_ragas_dataset
from src.mlops.experiment_tracker import ExperimentTracker


def main(
    dataset_path: str,
    output_path: str,
    index_path: str = "",
    corpus_path: str = "",
    provider: str = "",
    model: str = "",
    track_mlflow: bool = True,
    experiment_name: str = "multimodal-rag-eval",
):
    samples = load_ragas_dataset(dataset_path)
    pipeline = None

    if index_path or corpus_path:
        from src.embeddings import CustomEmbedder
        from src.retrieval import (
            DenseRetriever,
            Document,
            FAISSVectorStore,
            HybridRetriever,
            RAGPipeline,
            SparseRetriever,
        )

        embedder = CustomEmbedder()
        if index_path:
            store = FAISSVectorStore(embedding_dim=embedder.embedding_dim)
            store.load(index_path)
        else:
            rows = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
            embeddings = embedder.encode([r["text"] for r in rows])
            store = FAISSVectorStore(embedding_dim=embedder.embedding_dim, index_type="flat")
            store.add_documents(
                [
                    Document(
                        id=r["chunk_id"],
                        text=r["text"],
                        embedding=embeddings[i],
                        metadata={
                            "document_id": r["document_id"],
                            "source_file": r["source_file"],
                            "page_number": r["page_number"],
                        },
                    )
                    for i, r in enumerate(rows)
                ]
            )

        documents = store.get_all_documents()
        pipeline = RAGPipeline(
            retriever=HybridRetriever(
                DenseRetriever(store, embedder),
                SparseRetriever(documents),
            ),
            model_name=model or None,
            provider_name=provider or None,
        )

    eval_llm = (
        pipeline.llm_provider.get_chat_model()
        if pipeline is not None and pipeline.llm_provider is not None
        else None
    )
    eval_result = evaluate_ragas(samples, pipeline=pipeline, llm=eval_llm)
    report = {
        "dataset": str(dataset_path),
        "num_samples": len(samples),
        "evaluation": eval_result,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if track_mlflow:
        tracker = ExperimentTracker(experiment_name=experiment_name)
        run_id = tracker.start_run(
            run_name=f"eval_{eval_result.get('evaluation_type', 'proxy')}",
            tags={"evaluation_type": str(eval_result.get("evaluation_type", "offline_proxy"))},
        )
        tracker.log_params(
            {
                "dataset": str(dataset_path),
                "num_samples": len(samples),
                "provider": provider or "none",
                "model": model or "none",
            }
        )
        numeric_metrics = {
            k: float(v) for k, v in eval_result.items() if isinstance(v, (int, float))
        }
        for tk, tv in (eval_result.get("token_usage") or {}).items():
            if isinstance(tv, (int, float)):
                numeric_metrics[f"token_{tk}"] = float(tv)
        tracker.log_metrics(numeric_metrics)
        tracker.log_artifact(destination)
        tracker.end_run()
        report["mlflow_run_id"] = run_id

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/evaluation/ragas_dataset.json")
    parser.add_argument("--output", default="artifacts/evaluation/offline_proxy.json")
    parser.add_argument(
        "--index", default="", help="Optional persisted FAISS index for real pipeline evaluation"
    )
    parser.add_argument(
        "--corpus", default="", help="Optional benchmark corpus JSON to index for evaluation"
    )
    parser.add_argument(
        "--provider", default="", help="Optional LLM provider (groq, openrouter, ollama)"
    )
    parser.add_argument("--model", default="", help="Optional LLM model override")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow run logging")
    parser.add_argument("--experiment-name", default="multimodal-rag-eval")
    args = parser.parse_args()
    main(
        args.dataset,
        args.output,
        args.index,
        args.corpus,
        args.provider,
        args.model,
        track_mlflow=not args.no_mlflow,
        experiment_name=args.experiment_name,
    )
