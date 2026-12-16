"""Phase 4 tests: CLIP/SigLIP visual embeddings, visual retrieval, page rendering, and multimodal endpoints."""

import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api import auth, server
from src.embeddings import VisualEmbedder
from src.preprocessing import extract_visual_assets
from src.preprocessing.pdf_parser import ImageExtractor
from src.retrieval import (
    Document,
    FAISSVectorStore,
    MultimodalHybridRetriever,
    VisualRetriever,
    build_document_tools,
)
from src.retrieval.hybrid_search import DenseRetriever, HybridRetriever, SparseRetriever


def _make_colored_chart_image(path: Path, rgb: tuple[int, int, int]) -> Path:
    img = Image.new("RGB", (120, 120), color=rgb)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 40, 45, 100], fill=(255, 255, 255))
    draw.rectangle([60, 20, 85, 100], fill=(240, 240, 240))
    img.save(path, format="PNG")
    return path


def _color_visual_embedder() -> VisualEmbedder:
    """Deterministic RGB-semantic CLIP stub for offline multimodal tests."""

    def encode_imgs(images):
        vecs = []
        for img in images:
            arr = np.asarray(img.resize((8, 8)), dtype=np.float32)
            mean_rgb = arr.mean(axis=(0, 1)) / 255.0
            vec = np.zeros(8, dtype=np.float32)
            vec[:3] = mean_rgb
            vecs.append(vec)
        return np.vstack(vecs)

    def encode_texts(texts):
        vecs = []
        for text in texts:
            low = text.lower()
            vec = np.zeros(8, dtype=np.float32)
            if "revenue" in low or "red" in low or "chart" in low:
                vec[0] = 1.0
            if "pipeline" in low or "green" in low or "diagram" in low:
                vec[1] = 1.0
            if "blue" in low or "latency" in low:
                vec[2] = 1.0
            if np.linalg.norm(vec) == 0:
                vec[3] = 1.0
            vecs.append(vec)
        return np.vstack(vecs)

    return VisualEmbedder(
        model_name="openai/clip-vit-base-patch32",
        embedding_dim=8,
        encode_image_fn=encode_imgs,
        encode_text_fn=encode_texts,
    )


def test_visual_embedder_clip_and_siglip_dims_and_similarity(tmp_path):
    clip_default = VisualEmbedder(model_name="openai/clip-vit-base-patch32")
    siglip_default = VisualEmbedder(model_name="google/siglip-base-patch16-224")
    assert clip_default.embedding_dim == 512
    assert siglip_default.embedding_dim == 768
    assert siglip_default._is_siglip() is True

    chart_red = _make_colored_chart_image(tmp_path / "rev.png", (220, 20, 20))
    diagram_green = _make_colored_chart_image(tmp_path / "pipe.png", (20, 220, 20))

    ve = _color_visual_embedder()
    img_embs = ve.encode_images([chart_red, diagram_green])
    assert img_embs.shape == (2, 8)
    q_rev = ve.encode_text("Find the chart that shows revenue growth")
    sims = ve.similarity(q_rev, img_embs)[0]
    assert sims[0] > sims[1]


def test_visual_retriever_text_image_and_tenant_isolation(tmp_path):
    ve = _color_visual_embedder()
    vis_store = FAISSVectorStore(embedding_dim=8, index_type="flat")
    vis_ret = VisualRetriever(vector_store=vis_store, visual_embedder=ve)

    chart_red = _make_colored_chart_image(tmp_path / "alice_rev.png", (230, 10, 10))
    diagram_green = _make_colored_chart_image(tmp_path / "bob_pipe.png", (10, 230, 10))

    vis_ret.index_visual_assets(
        [
            {
                "image_path": str(chart_red),
                "document_id": "doc_alice",
                "source_file": "alice_report.pdf",
                "page_number": 3,
                "content_type": "image",
                "text": "Quarterly revenue growth bar chart",
            }
        ],
        owner_scope={"owner_id": "alice", "tenant_id": "t_a"},
    )
    vis_ret.index_visual_assets(
        [
            {
                "image_path": str(diagram_green),
                "document_id": "doc_bob",
                "source_file": "bob_arch.pdf",
                "page_number": 12,
                "content_type": "image",
                "text": "Data pipeline architecture diagram",
            }
        ],
        owner_scope={"owner_id": "bob", "tenant_id": "t_b"},
    )

    # Text-to-image for Alice finds only Alice's chart
    alice_hits = vis_ret.retrieve_by_text(
        "revenue growth chart", top_k=5, filter_metadata={"owner_id": "alice", "tenant_id": "t_a"}
    )
    assert len(alice_hits) == 1
    assert alice_hits[0].document.metadata["source_file"] == "alice_report.pdf"
    assert alice_hits[0].document.metadata["page_number"] == 3

    # Image-to-text for Bob finds Bob's diagram and matching text
    text_store = FAISSVectorStore(embedding_dim=8, index_type="flat")
    txt_doc = Document(
        id="t_b:bob:1",
        text="Data pipeline architecture diagram connects ingestion workers to pgvector.",
        embedding=ve.encode_text("data pipeline architecture diagram"),
        metadata={
            "owner_id": "bob",
            "tenant_id": "t_b",
            "document_id": "doc_bob",
            "page_number": 12,
        },
    )
    text_store.add_documents([txt_doc])

    class FakeTextEmbedder:
        def encode(self, q):
            return ve.encode_text(q)

    hybrid_text = HybridRetriever(
        DenseRetriever(text_store, FakeTextEmbedder()),
        SparseRetriever([txt_doc]),
    )
    bundle = vis_ret.retrieve_text_for_image(
        diagram_green,
        text_retriever=hybrid_text,
        top_k=3,
        filter_metadata={"owner_id": "bob", "tenant_id": "t_b"},
    )
    assert len(bundle["visual_matches"]) == 1
    assert bundle["visual_matches"][0].document.metadata["page_number"] == 12
    assert len(bundle["text_matches"]) == 1

    # MultimodalHybridRetriever fuses text and visual hits
    mm = MultimodalHybridRetriever(text_retriever=hybrid_text, visual_retriever=vis_ret)
    fused = mm.retrieve(
        "pipeline architecture diagram",
        top_k=5,
        filter_metadata={"owner_id": "bob", "tenant_id": "t_b"},
    )
    assert len(fused) == 2

    # Agent tool search_document_images uses visual_retriever
    tools = {
        t.name: t
        for t in build_document_tools(
            retriever=hybrid_text,
            vector_store=text_store,
            filter_metadata={"owner_id": "bob", "tenant_id": "t_b"},
            visual_retriever=vis_ret,
        )
    }
    tool_out = json.loads(tools["search_document_images"].invoke({"query": "pipeline diagram"}))
    assert tool_out["images"][0]["image_path"] == str(diagram_green)
    assert tool_out["images"][0]["page_number"] == 12


def test_pdf_page_rendering_and_multimodal_asset_extraction(tmp_path):
    fitz = pytest.importorskip("fitz")
    chart_png = _make_colored_chart_image(tmp_path / "embedded_chart.png", (200, 40, 40))

    pdf_path = tmp_path / "multimodal_sample.pdf"
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((50, 50), "Page 1 Financial Revenue Summary and Chart")
    page1.insert_image(fitz.Rect(50, 80, 200, 230), filename=str(chart_png))

    # Page 2 simulates a scanned page with an embedded image and no native text
    page2 = doc.new_page()
    scan_png = _make_colored_chart_image(tmp_path / "scan_page.png", (20, 40, 200))
    page2.insert_image(fitz.Rect(40, 40, 240, 240), filename=str(scan_png))
    doc.save(str(pdf_path))
    doc.close()

    extractor = ImageExtractor(output_dir=tmp_path / "extracted", generate_captions=False)
    rendered = extractor.render_pages(pdf_path, dpi=72)
    assert [r["page"] for r in rendered] == [1, 2]
    assert all(Path(r["path"]).exists() for r in rendered)

    assets = extract_visual_assets(
        pdf_path,
        "multimodal_sample.pdf",
        document_id="doc_mm",
        render_pages=True,
        dpi=72,
        output_dir=tmp_path / "assets",
    )
    content_types = {a["content_type"] for a in assets}
    assert "page_image" in content_types
    assert "image" in content_types
    assert {a["page_number"] for a in assets} == {1, 2}


def test_fastapi_visual_ingestion_and_multimodal_query_endpoints(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "faiss")
    monkeypatch.setenv("AUTO_INIT_ON_STARTUP", "false")
    monkeypatch.setattr(auth, "_auth", None)
    monkeypatch.setattr(auth, "_rate_limiter", None)
    monkeypatch.setattr(server, "vector_store", None)
    monkeypatch.setattr(server, "visual_retriever", None)
    monkeypatch.setattr(server, "rag_pipeline", None)
    monkeypatch.setattr(server, "embedder", None)

    jwt_auth = auth.get_auth()
    user_a = jwt_auth.create_user("alice", "alice@example.com", tenant_id="tenant_a")
    user_b = jwt_auth.create_user("bob", "bob@example.com", tenant_id="tenant_b")

    ve = _color_visual_embedder()
    vis_ret = VisualRetriever(
        vector_store=FAISSVectorStore(embedding_dim=8, index_type="flat"),
        visual_embedder=ve,
    )
    monkeypatch.setattr(server, "visual_retriever", vis_ret)

    class FakeTextEmbedder:
        embedding_dim = 8

        def encode(self, texts, show_progress=False):
            if isinstance(texts, str):
                return ve.encode_text(texts)
            return ve.encode_text(texts)

    monkeypatch.setattr(server, "CustomEmbedder", FakeTextEmbedder)
    monkeypatch.setattr(
        server,
        "create_vector_store",
        lambda embedding_dim, **kwargs: FAISSVectorStore(
            embedding_dim=embedding_dim, index_type="flat"
        ),
    )

    chart_path = _make_colored_chart_image(tmp_path / "revenue_chart.png", (230, 15, 15))
    monkeypatch.setattr(
        server,
        "_extract_visual_sources",
        lambda path, filename, doc_id: [
            {
                "image_path": str(chart_path),
                "page_image_path": str(chart_path),
                "page_number": 1,
                "content_type": "image",
                "source_file": filename,
                "document_id": doc_id,
                "text": "Revenue growth chart showing Q4 increase",
            }
        ],
    )
    monkeypatch.setattr(server, "_extract_upload_text", lambda path, filename: [])

    client = TestClient(server.app)

    # Alice uploads a chart image with 0 OCR text (pure visual asset)
    up = client.post(
        "/ingest/upload",
        headers={"X-API-Key": user_a.api_key},
        files=[("files", ("revenue_chart.png", chart_path.read_bytes(), "image/png"))],
    )
    assert up.status_code == 200
    assert up.json()["visual_assets_indexed"] == 1

    server.rag_pipeline.enable_reranking = False
    server.rag_pipeline._generate = lambda prompt: "The revenue chart shows Q4 increase [Source 1]."

    # /query returns page-level visual citation reference
    q = client.post(
        "/query",
        headers={"X-API-Key": user_a.api_key},
        json={"question": "What does the revenue chart show?", "top_k": 3},
    )
    assert q.status_code == 200
    assert q.json()["sources"][0]["page_image_path"] == str(chart_path)

    # /query/visual finds Alice's chart for Alice, and returns empty for Bob
    vis_a = client.post(
        "/query/visual",
        headers={"X-API-Key": user_a.api_key},
        json={"question": "revenue growth chart", "top_k": 3},
    )
    assert vis_a.status_code == 200
    assert len(vis_a.json()["results"]) == 1
    assert vis_a.json()["results"][0]["image_path"] == str(chart_path)

    vis_b = client.post(
        "/query/visual",
        headers={"X-API-Key": user_b.api_key},
        json={"question": "revenue growth chart", "top_k": 3},
    )
    assert vis_b.status_code == 200
    assert vis_b.json()["results"] == []

    # /query/visual/image performs image-to-image + image-to-text retrieval
    img_q = client.post(
        "/query/visual/image?top_k=3",
        headers={"X-API-Key": user_a.api_key},
        files={"file": ("query.png", chart_path.read_bytes(), "image/png")},
    )
    assert img_q.status_code == 200
    assert len(img_q.json()["visual_matches"]) == 1
    assert len(img_q.json()["text_matches"]) >= 1
