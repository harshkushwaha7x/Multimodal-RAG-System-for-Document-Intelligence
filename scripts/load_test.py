"""Small production smoke/load test: python scripts/load_test.py --requests 30 --concurrency 6"""
import argparse
import asyncio
import statistics
import time
import httpx


async def main(url, requests_count, concurrency):
    semaphore = asyncio.Semaphore(concurrency)
    latencies, errors = [], 0

    async with httpx.AsyncClient(timeout=120) as client:
        async def one(index):
            nonlocal errors
            async with semaphore:
                started = time.perf_counter()
                try:
                    response = await client.post(url, json={"question": f"What is document {index}?"})
                    response.raise_for_status()
                    latencies.append((time.perf_counter() - started) * 1000)
                except Exception:
                    errors += 1
        await asyncio.gather(*(one(i) for i in range(requests_count)))

    ordered = sorted(latencies)
    percentile = lambda p: ordered[min(len(ordered)-1, int(len(ordered)*p/100))] if ordered else 0
    print({"requests": requests_count, "concurrency": concurrency, "successes": len(latencies),
           "errors": errors, "mean_latency_ms": statistics.mean(latencies) if latencies else 0,
           "p50_latency_ms": percentile(50), "p95_latency_ms": percentile(95)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/query")
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args()
    asyncio.run(main(args.url, args.requests, args.concurrency))
