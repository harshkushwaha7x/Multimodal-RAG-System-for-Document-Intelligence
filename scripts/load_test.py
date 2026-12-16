"""Small production smoke/load test."""
import argparse
import asyncio
import logging
import statistics
import time
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)


async def main(
    url, requests_count, concurrency, auth_token=None, warmup=2, query_file=None
):
    semaphore = asyncio.Semaphore(concurrency)
    latencies, errors = [], 0
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    questions = []
    wall_started = time.perf_counter()
    if query_file:
        content = await asyncio.to_thread(Path(query_file).read_text, encoding="utf-8")
        questions = [line.strip() for line in content.splitlines() if line.strip()]

    async with httpx.AsyncClient(timeout=120) as client:
        for index in range(warmup):
            try:
                await client.post(url, json={"question": f"warmup {index}"}, headers=headers)
            except Exception as exc:
                logger.debug("Warm-up request failed: %s", exc)

        async def one(index):
            nonlocal errors
            async with semaphore:
                started = time.perf_counter()
                try:
                    question = (
                        questions[index % len(questions)]
                        if questions
                        else f"What is document {index}?"
                    )
                    response = await client.post(
                        url, json={"question": question}, headers=headers
                    )
                    response.raise_for_status()
                    latencies.append((time.perf_counter() - started) * 1000)
                except Exception as exc:
                    logger.debug("Load-test request failed: %s", exc)
                    errors += 1
        await asyncio.gather(*(one(i) for i in range(requests_count)))

    ordered = sorted(latencies)
    def percentile(percent):
        if not ordered:
            return 0
        return ordered[min(len(ordered) - 1, int(len(ordered) * percent / 100))]

    elapsed = time.perf_counter() - wall_started
    print(
        {
            "requests": requests_count,
            "concurrency": concurrency,
            "successes": len(latencies),
            "errors": errors,
            "mean_latency_ms": statistics.mean(latencies) if latencies else 0,
            "p50_latency_ms": percentile(50),
            "p95_latency_ms": percentile(95),
            "throughput_requests_per_second": requests_count / max(elapsed, 0.001),
            "error_rate": errors / max(requests_count, 1),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/query")
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--auth-token")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--query-file")
    args = parser.parse_args()
    asyncio.run(main(args.url, args.requests, args.concurrency, args.auth_token, args.warmup, args.query_file))
