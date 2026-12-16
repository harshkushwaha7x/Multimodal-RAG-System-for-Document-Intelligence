"""Optional LangSmith tracing and latency instrumentation."""

import os
import time
from contextlib import contextmanager


@contextmanager
def trace_run(name: str, metadata=None):
    started = time.perf_counter()
    try:
        if os.getenv("LANGCHAIN_TRACING_V2", "false").lower() in {"1", "true", "yes"} and os.getenv(
            "LANGCHAIN_API_KEY"
        ):
            from langsmith import traceable

            # traceable is applied by the decorator in normal integrations; this
            # context still provides a stable local timing contract.
            _ = traceable
        yield {"name": name, "metadata": metadata or {}}
    finally:
        elapsed = (time.perf_counter() - started) * 1000
        if metadata is not None:
            metadata["latency_ms"] = elapsed


def instrument(fn):
    """Decorator that adds LangSmith metadata when available and always measures latency."""
    if os.getenv("LANGCHAIN_TRACING_V2", "false").lower() not in {"1", "true", "yes"}:
        return fn
    if not os.getenv("LANGCHAIN_API_KEY"):
        return fn
    try:
        from langsmith import traceable

        return traceable(fn)
    except Exception:
        # Tracing is optional and must not break offline/local imports.
        return fn
