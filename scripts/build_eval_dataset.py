"""
Build a reproducible 110-question evaluation dataset and matching multi-type corpus.

Covers prose technical docs, financial tables, scanned OCR logs, chart/diagram
captions, policy/SLA clauses, multi-document comparisons, and no-answer cases.
"""

import json
from pathlib import Path
from typing import Dict, List


def _corpus_entries() -> List[Dict]:
    entries: List[Dict] = []

    # 1. Financial Report (20 chunks across pages 1-10)
    quarters = [
        (
            "Q1 2024",
            1,
            "14.2M",
            "3.1M",
            "21.8%",
            "112",
            "North America led cloud adoption at 62% of bookings.",
        ),
        (
            "Q2 2024",
            2,
            "16.8M",
            "3.9M",
            "23.2%",
            "124",
            "Enterprise ARR grew 28% year-over-year after releasing v2.1.",
        ),
        (
            "Q3 2024",
            3,
            "19.5M",
            "4.8M",
            "24.6%",
            "138",
            "EMEA expansion added 14 regulated banking customers.",
        ),
        (
            "Q4 2024",
            4,
            "22.4M",
            "5.7M",
            "25.4%",
            "150",
            "Annual net dollar retention reached 118% across enterprise accounts.",
        ),
        (
            "Q1 2025",
            5,
            "24.1M",
            "6.2M",
            "25.7%",
            "161",
            "Self-hosted pgvector deployments accounted for 41% of new deals.",
        ),
    ]
    for q_name, page, rev, op_inc, margin, headcount, note in quarters:
        entries.append(
            {
                "chunk_id": f"fin-2025-p{page}-text",
                "document_id": "fin-2025",
                "source_file": "annual_financial_report_2025.pdf",
                "page_number": page,
                "section": f"{q_name} Financial Summary",
                "content_type": "text",
                "text": f"In {q_name}, total revenue reached {rev} with operating income of {op_inc} and a {margin} operating margin. Headcount stood at {headcount} full-time staff. {note}",
                "qa": [
                    (
                        f"What was the total revenue in {q_name}?",
                        f"In {q_name}, total revenue reached {rev}.",
                        "direct_factual",
                        "easy",
                    ),
                    (
                        f"What operating margin and headcount were reported for {q_name}?",
                        f"{q_name} reported a {margin} operating margin and {headcount} full-time staff.",
                        "direct_factual",
                        "medium",
                    ),
                    (
                        f"What business highlight was noted for {q_name}?",
                        note,
                        "direct_factual",
                        "medium",
                    ),
                ],
            }
        )

    table_rows = [
        (6, "Cloud Subscriptions", "12.4M", "18.9M", "+52.4%"),
        (7, "Enterprise Support", "3.1M", "4.2M", "+35.5%"),
        (8, "Professional Services", "2.0M", "2.5M", "+25.0%"),
        (9, "Hardware Appliances", "1.4M", "1.1M", "-21.4%"),
        (10, "Training & Certification", "0.6M", "0.9M", "+50.0%"),
    ]
    for page, segment, fy24, fy25, yoy in table_rows:
        entries.append(
            {
                "chunk_id": f"fin-2025-p{page}-table",
                "document_id": "fin-2025",
                "source_file": "annual_financial_report_2025.pdf",
                "page_number": page,
                "section": f"Segment Breakdown - {segment}",
                "content_type": "table",
                "text": (
                    f"| Segment | FY2024 | FY2025 | YoY Change |\n"
                    f"| --- | --- | --- | --- |\n"
                    f"| {segment} | {fy24} | {fy25} | {yoy} |"
                ),
                "qa": [
                    (
                        f"What was FY2025 revenue for {segment} in the financial table?",
                        f"FY2025 revenue for {segment} was {fy25} ({yoy} YoY from {fy24}).",
                        "table",
                        "easy",
                    ),
                    (
                        f"How did {segment} revenue change year-over-year from FY2024 to FY2025?",
                        f"{segment} changed by {yoy} from {fy24} in FY2024 to {fy25} in FY2025.",
                        "table",
                        "medium",
                    ),
                ],
            }
        )

    # 2. Architecture & Engineering Spec (25 QA)
    arch_topics = [
        (
            1,
            "Vector Storage",
            "PostgreSQL 16 with pgvector stores chunk embeddings using HNSW cosine indexes with m=16 and ef_construction=64.",
        ),
        (
            2,
            "Hybrid Retrieval",
            "Hybrid search fuses dense vector cosine similarity and sparse BM25 lexical scores via Reciprocal Rank Fusion with k=60.",
        ),
        (
            3,
            "Cross-Encoder Reranking",
            "Candidate chunks from hybrid retrieval (top_k=20) are rescored by ms-marco-MiniLM-L-6-v2 down to final_k=5.",
        ),
        (
            4,
            "Agentic Orchestration",
            "LangGraph orchestrates a ReAct loop with bind_tools, SafeToolNode, max_tool_calls=6, and SQLite conversation checkpointing.",
        ),
        (
            5,
            "Multi-Provider Inference",
            "The LLMProvider layer supports Groq, OpenRouter, OpenAI-compatible endpoints, and local Ollama with sequential fallback.",
        ),
        (
            6,
            "Tenant Isolation",
            "Every indexed chunk records owner_id and tenant_id metadata, enforced in dense search, BM25 filtering, and Redis cache keys.",
        ),
        (
            7,
            "Rate Limiting",
            "RedisRateLimiter enforces sliding-window limits of 60 requests per minute and 1000 requests per hour per user.",
        ),
        (
            8,
            "Document Chunking",
            "StructureAwareChunker tracks headings, preserves pipe tables intact, and links child chunks to section parent_id blocks.",
        ),
        (
            9,
            "Citation Verification",
            "CitationVerifier validates document_id, page_number, chunk_id, tenant scope, and lexical claim support before returning answers.",
        ),
        (
            10,
            "Streaming Transport",
            "FastAPI exposes /query/stream and /query/agentic/stream using Server-Sent Events with token, tool_start, tool_end, and done events.",
        ),
        (
            11,
            "Upload Validation",
            "Uploads are capped at 25 MB by default and verified against PDF (%PDF) or image magic bytes before extraction.",
        ),
        (
            12,
            "Kubernetes Ingress",
            "NGINX Ingress rewrites /api(/|$)(.*) to /$2 when forwarding traffic to the rag-api service on port 8000.",
        ),
    ]
    for page, section, text in arch_topics:
        entries.append(
            {
                "chunk_id": f"arch-spec-p{page}-text",
                "document_id": "arch-spec",
                "source_file": "enterprise_rag_architecture.pdf",
                "page_number": page,
                "section": section,
                "content_type": "text",
                "text": text,
                "qa": [
                    (
                        f"How does the system implement {section.lower()}?",
                        text,
                        "direct_factual",
                        "easy" if page <= 6 else "medium",
                    ),
                    (
                        f"Which technical parameters or mechanisms govern {section.lower()}?",
                        text,
                        "direct_factual",
                        "medium",
                    ),
                ],
            }
        )

    # 3. Scanned OCR Facility Inspection Logs (18 QA)
    inspections = [
        (
            1,
            "FAC-101",
            "2025-01-14",
            "PASSED",
            "0.02 ppm",
            "Backup generator passed 4-hour load bank test without voltage drop.",
        ),
        (
            2,
            "FAC-102",
            "2025-01-21",
            "CONDITIONAL",
            "0.08 ppm",
            "Chiller unit B requires gasket replacement within 14 days.",
        ),
        (
            3,
            "FAC-103",
            "2025-02-03",
            "PASSED",
            "0.01 ppm",
            "Cleanroom HEPA differential pressure measured at 18 Pa across Zone 3.",
        ),
        (
            4,
            "FAC-104",
            "2025-02-17",
            "FAILED",
            "0.19 ppm",
            "Solvent exhaust fan #2 exceeded particulate threshold; operations halted.",
        ),
        (
            5,
            "FAC-105",
            "2025-03-02",
            "PASSED",
            "0.03 ppm",
            "Fire suppression hydrostatic valve inspected and sealed by inspector R. Patel.",
        ),
        (
            6,
            "FAC-106",
            "2025-03-19",
            "PASSED",
            "0.02 ppm",
            "Server room UPS batteries tested at 98.4% rated capacity.",
        ),
    ]
    for page, fac_id, date, status, reading, summary in inspections:
        entries.append(
            {
                "chunk_id": f"ocr-insp-p{page}-ocr",
                "document_id": "ocr-insp",
                "source_file": "scanned_safety_inspections_2025.pdf",
                "page_number": page,
                "section": f"Inspection {fac_id}",
                "content_type": "ocr",
                "text": f"[OCR] Facility {fac_id} inspected on {date}. Status: {status}. Air particulate reading: {reading}. Notes: {summary}",
                "qa": [
                    (
                        f"What was the inspection status and date for facility {fac_id}?",
                        f"Facility {fac_id} received status {status} on {date}.",
                        "scanned_document",
                        "easy",
                    ),
                    (
                        f"What particulate reading and finding were recorded for {fac_id}?",
                        f"{fac_id} recorded {reading}: {summary}",
                        "scanned_document",
                        "medium",
                    ),
                    (
                        f"Which facility inspection recorded particulate reading {reading}?",
                        f"Facility {fac_id} on {date} recorded {reading} ({status}).",
                        "scanned_document",
                        "medium",
                    ),
                ],
            }
        )

    # 4. Visual Charts & Diagrams (18 QA)
    visuals = [
        (
            1,
            "Figure 1: Quarterly Revenue Bar Chart",
            "Bar chart comparing Q1-Q4 2024 revenue rising steadily from 14.2M to 22.4M with Cloud Subscriptions shown as the tallest stacked bar.",
        ),
        (
            2,
            "Figure 2: P95 Retrieval Latency Line Plot",
            "Line graph showing P95 retrieval latency: Dense-only at 14 ms, BM25 at 6 ms, Hybrid RRF at 19 ms, and Hybrid+CrossEncoder at 48 ms.",
        ),
        (
            3,
            "Figure 3: LangGraph ReAct State Diagram",
            "Architecture diagram showing User Query entering Agent node, conditional edge to ToolNode (retrieve, compare, tables, images, verify), looping back to Agent until END.",
        ),
        (
            4,
            "Figure 4: Multi-Tenant Isolation Schematic",
            "Diagram illustrating User A accessing only Tenant A chunks in pgvector and Redis while User B requests are isolated to Tenant B.",
        ),
        (
            5,
            "Figure 5: OCR Confidence Heatmap",
            "Heatmap across 120 scanned pages showing 94% of pages achieving >0.92 OCR confidence after grayscale deskew and Otsu thresholding.",
        ),
        (
            6,
            "Figure 6: Embedding Recall@5 Comparison",
            "Grouped column chart showing Recall@5 improving from 0.71 (BM25) and 0.76 (Dense) to 0.85 (Hybrid RRF) and 0.91 (Hybrid + Reranker).",
        ),
    ]
    for page, title, caption in visuals:
        entries.append(
            {
                "chunk_id": f"visual-deck-p{page}-image",
                "document_id": "visual-deck",
                "source_file": "q4_metrics_and_diagrams.pdf",
                "page_number": page,
                "section": title,
                "content_type": "image",
                "text": f"{title}. {caption}",
                "qa": [
                    (
                        f"What does {title} show?",
                        caption,
                        "image_based",
                        "easy",
                    ),
                    (
                        f"Summarize the quantitative or structural insight in {title.split(':', 1)[1].strip()}.",
                        caption,
                        "image_based",
                        "medium",
                    ),
                    (
                        f"Which figure on page {page} illustrates {title.split(':', 1)[1].strip().lower()}?",
                        f"{title} on page {page}: {caption}",
                        "image_based",
                        "medium",
                    ),
                ],
            }
        )

    # 5. Legal & Compliance Policy (14 QA)
    policies = [
        (
            1,
            "SLA Uptime",
            "Enterprise tier guarantees 99.95% monthly API availability excluding scheduled 2-hour Sunday maintenance windows.",
        ),
        (
            2,
            "Data Retention",
            "Uploaded customer documents are encrypted with AES-256 at rest and purged within 30 days of tenant deletion.",
        ),
        (
            3,
            "Audit Logging",
            "Every document ingestion, deletion, and retrieval event logs user_id, tenant_id, timestamp, and document_id for 365 days.",
        ),
        (
            4,
            "Access Control",
            "Production deployments mandate JWT Bearer or X-API-Key authentication with HMAC constant-time digest verification.",
        ),
        (
            5,
            "PII Redaction",
            "Optional preprocessing redacts SSNs and payment card PANs prior to embedding generation in regulated healthcare tenants.",
        ),
        (
            6,
            "Incident Response",
            "Confirmed cross-tenant security incidents trigger mandatory customer notification within 24 hours.",
        ),
        (
            7,
            "Model Governance",
            "Customer tenant documents are never used to train external foundation models hosted on third-party inference providers.",
        ),
    ]
    for page, clause, text in policies:
        entries.append(
            {
                "chunk_id": f"sec-policy-p{page}-text",
                "document_id": "sec-policy",
                "source_file": "enterprise_security_and_sla.pdf",
                "page_number": page,
                "section": clause,
                "content_type": "text",
                "text": text,
                "qa": [
                    (
                        f"What is the policy regarding {clause.lower()}?",
                        text,
                        "direct_factual",
                        "easy",
                    ),
                    (
                        f"What specific numerical SLA or compliance requirement applies to {clause.lower()}?",
                        text,
                        "direct_factual",
                        "medium",
                    ),
                ],
            }
        )

    return entries


def build_dataset():
    entries = _corpus_entries()
    corpus = []
    questions: List[Dict] = []

    q_counter = 1
    for entry in entries:
        corpus.append(
            {
                "chunk_id": entry["chunk_id"],
                "document_id": entry["document_id"],
                "source_file": entry["source_file"],
                "page_number": entry["page_number"],
                "section": entry["section"],
                "content_type": entry["content_type"],
                "text": entry["text"],
            }
        )
        for question, answer, category, difficulty in entry["qa"]:
            qid = f"eval-{q_counter:03d}"
            q_counter += 1
            questions.append(
                {
                    "id": qid,
                    "question": question,
                    "reference_answer": answer,
                    "ground_truth": answer,
                    "relevant_document_ids": [entry["document_id"]],
                    "relevant_doc_ids": [entry["document_id"]],
                    "relevant_pages": [entry["page_number"]],
                    "relevant_chunk_ids": [entry["chunk_id"]],
                    "ground_truth_context": [entry["text"]],
                    "reference_contexts": [entry["text"]],
                    "expected_sources": [
                        {"source_file": entry["source_file"], "page": entry["page_number"]}
                    ],
                    "category": category,
                    "difficulty": difficulty,
                }
            )

    # 6. Multi-document & Comparison QA (10 QA)
    multi_doc_cases = [
        (
            "Compare Q1 2024 revenue with Q4 2024 revenue and explain the key growth drivers.",
            "Revenue grew from 14.2M in Q1 2024 to 22.4M in Q4 2024, driven by cloud adoption and 118% net dollar retention.",
            ["fin-2025"],
            [1, 4],
            ["fin-2025-p1-text", "fin-2025-p4-text"],
            "comparison",
        ),
        (
            "Compare Cloud Subscriptions growth with Hardware Appliances growth in FY2025.",
            "Cloud Subscriptions grew +52.4% (12.4M to 18.9M) while Hardware Appliances declined -21.4% (1.4M to 1.1M).",
            ["fin-2025"],
            [6, 9],
            ["fin-2025-p6-table", "fin-2025-p9-table"],
            "comparison",
        ),
        (
            "How do the P95 latency chart and the Hybrid Retrieval architecture relate?",
            "Hybrid RRF combines dense and sparse search (19 ms P95), and adding Cross-Encoder reranking brings P95 latency to 48 ms while boosting Recall@5 to 0.91.",
            ["arch-spec", "visual-deck"],
            [2, 3, 6],
            [
                "arch-spec-p2-text",
                "arch-spec-p3-text",
                "visual-deck-p2-image",
                "visual-deck-p6-image",
            ],
            "multi_document",
        ),
        (
            "How do tenant isolation in the architecture and the audit logging policy work together?",
            "Chunks store owner_id and tenant_id enforced across search and cache, while audit logging records user_id, tenant_id, and document_id for 365 days.",
            ["arch-spec", "sec-policy"],
            [6, 3],
            ["arch-spec-p6-text", "sec-policy-p3-text"],
            "multi_document",
        ),
        (
            "Which facility inspections did NOT pass outright in early 2025 and why?",
            "FAC-102 was CONDITIONAL (chiller gasket replacement needed) and FAC-104 FAILED (exhaust fan #2 exceeded particulate threshold at 0.19 ppm).",
            ["ocr-insp"],
            [2, 4],
            ["ocr-insp-p2-ocr", "ocr-insp-p4-ocr"],
            "multi_document",
        ),
        (
            "How do Q1 2025 pgvector deployment figures align with the vector storage architecture?",
            "Self-hosted pgvector deployments represented 41% of Q1 2025 deals, backed by PostgreSQL 16 HNSW cosine indexing.",
            ["fin-2025", "arch-spec"],
            [5, 1],
            ["fin-2025-p5-text", "arch-spec-p1-text"],
            "multi_document",
        ),
        (
            "Compare the authentication policy with the upload validation controls.",
            "Production requires JWT/API-Key HMAC verification, while uploads enforce a 25 MB limit and PDF/image magic-byte checks.",
            ["sec-policy", "arch-spec"],
            [4, 11],
            ["sec-policy-p4-text", "arch-spec-p11-text"],
            "comparison",
        ),
        (
            "How does Figure 3 align with the Agentic Orchestration specification?",
            "Figure 3 depicts the LangGraph ReAct state loop matching the spec's bind_tools, SafeToolNode, max_tool_calls=6, and SQLite checkpointing.",
            ["visual-deck", "arch-spec"],
            [3, 4],
            ["visual-deck-p3-image", "arch-spec-p4-text"],
            "multi_document",
        ),
    ]
    chunk_by_id = {c["chunk_id"]: c for c in corpus}
    for question, answer, doc_ids, pages, chunk_ids, cat in multi_doc_cases:
        qid = f"eval-{q_counter:03d}"
        q_counter += 1
        ctxs = [chunk_by_id[cid]["text"] for cid in chunk_ids]
        srcs = [
            {
                "source_file": chunk_by_id[cid]["source_file"],
                "page": chunk_by_id[cid]["page_number"],
            }
            for cid in chunk_ids
        ]
        questions.append(
            {
                "id": qid,
                "question": question,
                "reference_answer": answer,
                "ground_truth": answer,
                "relevant_document_ids": doc_ids,
                "relevant_doc_ids": doc_ids,
                "relevant_pages": pages,
                "relevant_chunk_ids": chunk_ids,
                "ground_truth_context": ctxs,
                "reference_contexts": ctxs,
                "expected_sources": srcs,
                "category": cat,
                "difficulty": "hard",
            }
        )

    # 7. Explicit No-Answer / Abstention QA (5 QA)
    no_answer_questions = [
        "What was the CEO's personal compensation bonus in FY2025?",
        "Which Kubernetes GPU driver version is installed on worker node 7?",
        "What was the Q2 2026 projected dividend payout per share?",
        "Who won the company's internal hackathon in December 2024?",
        "What is the Wi-Fi password for the FAC-103 cleanroom?",
    ]
    for question in no_answer_questions:
        qid = f"eval-{q_counter:03d}"
        q_counter += 1
        abstention = "The provided documents do not contain enough verified evidence to answer this question."
        questions.append(
            {
                "id": qid,
                "question": question,
                "reference_answer": abstention,
                "ground_truth": abstention,
                "relevant_document_ids": [],
                "relevant_doc_ids": [],
                "relevant_pages": [],
                "relevant_chunk_ids": [],
                "ground_truth_context": [],
                "reference_contexts": [],
                "expected_sources": [],
                "category": "no_answer",
                "difficulty": "medium",
            }
        )

    return corpus, questions


def main():
    corpus, questions = build_dataset()
    out_dir = Path("data/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_corpus.json").write_text(json.dumps(corpus, indent=2), encoding="utf-8")
    (out_dir / "ragas_dataset.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
    print(f"Wrote {len(corpus)} corpus chunks and {len(questions)} evaluation questions.")


if __name__ == "__main__":
    main()
