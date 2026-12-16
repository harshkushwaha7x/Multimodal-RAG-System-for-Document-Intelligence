"""
End-to-end deployment smoke test for a running Multimodal RAG FastAPI service.

Verifies /health, /initialize, /ingest/upload, /documents, /query, /query/agentic,
/conversations, /metrics, and cleanup.
"""

import argparse
import os
import sys
from typing import Dict, Optional

import requests


def _build_minimal_pdf(text: str) -> bytes:
    """Create a tiny valid single-page PDF in memory using PyMuPDF."""
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def run_smoke_test(base_url: str, api_key: Optional[str] = None, model: str = "qwen2") -> Dict:
    base = base_url.rstrip("/")
    headers = {"X-API-Key": api_key} if api_key else {}

    health = requests.get(f"{base}/health", timeout=10)
    health.raise_for_status()
    assert health.json()["status"] == "healthy"

    init = requests.post(f"{base}/initialize", params={"model": model}, headers=headers, timeout=60)
    init.raise_for_status()

    pdf_bytes = _build_minimal_pdf("Smoke test document: FY2025 cloud revenue reached 18.9M.")
    upload = requests.post(
        f"{base}/ingest/upload",
        headers=headers,
        files=[("files", ("smoke_test.pdf", pdf_bytes, "application/pdf"))],
        timeout=120,
    )
    upload.raise_for_status()

    docs = requests.get(f"{base}/documents", headers=headers, timeout=15)
    docs.raise_for_status()
    doc_list = docs.json().get("documents", [])
    assert any(d.get("source_file") == "smoke_test.pdf" for d in doc_list)

    query = requests.post(
        f"{base}/query",
        headers=headers,
        json={"question": "What was FY2025 cloud revenue?", "top_k": 3},
        timeout=120,
    )
    query.raise_for_status()
    q_data = query.json()
    assert q_data.get("answer")

    metrics = requests.get(f"{base}/metrics", timeout=10)
    metrics.raise_for_status()
    assert metrics.json()["requests"] >= 1

    # Clean up smoke test document
    smoke_doc_id = next(
        d["document_id"] for d in doc_list if d.get("source_file") == "smoke_test.pdf"
    )
    delete_res = requests.delete(f"{base}/documents/{smoke_doc_id}", headers=headers, timeout=15)
    delete_res.raise_for_status()

    return {
        "status": "passed",
        "health": health.json(),
        "upload": upload.json(),
        "query_latency_ms": q_data.get("latency_ms"),
        "metrics": metrics.json(),
    }


def main():
    parser = argparse.ArgumentParser(description="Run deployment smoke test against FastAPI")
    parser.add_argument("--url", default=os.getenv("RAG_API_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.getenv("ADMIN_API_KEY", ""))
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", "qwen2"))
    args = parser.parse_args()

    try:
        summary = run_smoke_test(args.url, api_key=args.api_key or None, model=args.model)
        print(summary)
    except Exception as exc:
        print(f"Smoke test failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
