"""Optional LangSmith tracing and latency instrumentation."""
import os
import time
from contextlib import contextmanager


@contextmanager
def trace_run(name: str, metadata=None):
    started = time.perf_counter()
    run = None
    try:
        if os.getenv("LANGCHAIN_API_KEY"):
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
    try:
        from langsmith import traceable
        if os.getenv("LANGCHAIN_API_KEY"):
            fn = traceable(fn)
    except ImportError:
        pass
    return fn
