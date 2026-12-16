"""
RAGAS dataset loading and evaluation.

Computes Faithfulness, Answer Relevancy, Context Precision, Context Recall,
and Answer Correctness using official RAGAS when available and configured;
otherwise labels deterministic lexical scores explicitly as offline_proxy.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List

import numpy as np


def load_ragas_dataset(path: str | Path = "data/evaluation/ragas_dataset.json") -> List[Dict]:
    with open(Path(path), encoding="utf-8") as handle:
        return json.load(handle)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", (text or "").lower()))


def _extract_ground_truth(item: Dict[str, Any]) -> str:
    return str(item.get("reference_answer") or item.get("ground_truth") or "")


def _extract_reference_contexts(item: Dict[str, Any]) -> List[str]:
    return list(
        item.get("contexts")
        or item.get("ground_truth_context")
        or item.get("reference_contexts")
        or []
    )


def evaluate_ragas(
    samples: List[Dict],
    pipeline: Any = None,
    llm: Any = None,
    embeddings: Any = None,
    max_failures: int = 10,
) -> Dict[str, Any]:
    """
    Evaluate a RAG pipeline or pre-computed predictions on a single fixed dataset.

    Returns official RAGAS metrics when `ragas` and evaluator LLM/embeddings are
    available; falls back to an explicitly labeled `offline_proxy` otherwise.
    """
    rows: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost_usd = 0.0

    for item in samples:
        question = item["question"]
        truth = _extract_ground_truth(item)
        if pipeline is not None:
            started = time.perf_counter()
            response = pipeline.query(question)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
            answer = response.answer
            contexts = [(c.text or c.text_snippet or "") for c in (response.citations or [])]
            usage = (response.metadata or {}).get("usage") or {}
            total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
            total_completion_tokens += int(usage.get("completion_tokens") or 0)
            total_cost_usd += float(usage.get("estimated_cost_usd") or 0.0)
        else:
            answer = str(item.get("answer") or truth)
            contexts = _extract_reference_contexts(item)

        rows.append(
            {
                "id": item.get("id", ""),
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": truth,
            }
        )

    latency_summary = {
        "mean_generation_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "p95_generation_latency_ms": (
            float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
        ),
    }
    usage_summary = {
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "estimated_cost_usd": round(total_cost_usd, 6),
    }

    if pipeline is not None:
        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas.metrics import (
                answer_correctness,
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )

            eval_kwargs: Dict[str, Any] = {
                "metrics": [
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall,
                    answer_correctness,
                ]
            }
            if llm is not None:
                eval_kwargs["llm"] = llm
            if embeddings is not None:
                eval_kwargs["embeddings"] = embeddings

            dataset = Dataset.from_list(
                [
                    {
                        "question": r["question"],
                        "answer": r["answer"],
                        "contexts": r["contexts"],
                        "ground_truth": r["ground_truth"],
                    }
                    for r in rows
                ]
            )
            result = evaluate(dataset, **eval_kwargs)
            failures = [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "answer": r["answer"][:200],
                    "ground_truth": r["ground_truth"][:200],
                }
                for r in rows[:max_failures]
                if not r["contexts"] and r["ground_truth"]
            ]
            return {
                "evaluation_type": "official_ragas",
                "num_samples": len(rows),
                "faithfulness": float(result["faithfulness"]),
                "answer_relevancy": float(result["answer_relevancy"]),
                "context_precision": float(result["context_precision"]),
                "context_recall": float(result["context_recall"]),
                "answer_correctness": float(result["answer_correctness"]),
                **latency_summary,
                "token_usage": usage_summary,
                "failure_examples": failures,
            }
        except Exception as exc:
            ragas_fallback_reason = str(exc)
    else:
        ragas_fallback_reason = "no_pipeline_configured"

    scores: Dict[str, List[float]] = {
        "faithfulness": [],
        "answer_relevancy": [],
        "context_precision": [],
        "context_recall": [],
        "answer_correctness": [],
    }
    failures = []

    for row in rows:
        truth = _tokens(row["ground_truth"])
        ctx = _tokens(" ".join(row["contexts"]))
        ans = _tokens(row["answer"])
        q_tok = _tokens(row["question"])

        f_score = len(ans & ctx) / len(ans) if ans else 0.0
        rel_score = len(ans & q_tok) / len(q_tok) if q_tok else 0.0
        cp_score = len(ctx & truth) / len(ctx) if ctx else 0.0
        cr_score = len(ctx & truth) / len(truth) if truth else 0.0
        ac_score = (2 * len(ans & truth) / (len(ans) + len(truth))) if (ans or truth) else 0.0

        scores["faithfulness"].append(f_score)
        scores["answer_relevancy"].append(rel_score)
        scores["context_precision"].append(cp_score)
        scores["context_recall"].append(cr_score)
        scores["answer_correctness"].append(ac_score)

        if ac_score < 0.25 and len(failures) < max_failures:
            failures.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "answer": row["answer"][:200],
                    "ground_truth": row["ground_truth"][:200],
                    "answer_correctness_proxy": round(ac_score, 4),
                }
            )

    return {
        "evaluation_type": "offline_proxy",
        "fallback_reason": ragas_fallback_reason,
        "num_samples": len(rows),
        "faithfulness": float(np.mean(scores["faithfulness"])) if scores["faithfulness"] else 0.0,
        "answer_relevancy": (
            float(np.mean(scores["answer_relevancy"])) if scores["answer_relevancy"] else 0.0
        ),
        "context_precision": (
            float(np.mean(scores["context_precision"])) if scores["context_precision"] else 0.0
        ),
        "context_recall": (
            float(np.mean(scores["context_recall"])) if scores["context_recall"] else 0.0
        ),
        "answer_correctness": (
            float(np.mean(scores["answer_correctness"])) if scores["answer_correctness"] else 0.0
        ),
        **latency_summary,
        "token_usage": usage_summary,
        "failure_examples": failures,
    }
