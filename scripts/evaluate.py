"""Run the reproducible offline evaluation report.

Official RAGAS evaluation requires a configured pipeline and evaluator model;
this command intentionally labels its no-model output as an offline proxy.
"""
import argparse
import json
from pathlib import Path

from src.evaluation.ragas_evaluation import evaluate_ragas, load_ragas_dataset


def main(dataset_path: str, output_path: str):
    samples = load_ragas_dataset(dataset_path)
    report = {
        "dataset": str(dataset_path),
        "num_samples": len(samples),
        "evaluation": evaluate_ragas(samples),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/evaluation/ragas_dataset.json")
    parser.add_argument("--output", default="artifacts/evaluation/offline_proxy.json")
    args = parser.parse_args()
    main(args.dataset, args.output)
