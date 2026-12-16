"""
Visual Document Retrieval and Multimodal Hybrid Fusion.

Indexes embedded figures, standalone images, and rendered PDF pages using
CLIP/SigLIP embeddings for text-to-image, image-to-image, and image-to-text
retrieval with strict tenant isolation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from PIL import Image

from ..embeddings.visual_embedder import VisualEmbedder
from ..utils import LoggerMixin, get_config, get_logger
from .vector_db import Document, SearchResult, VectorStore, create_vector_store

logger = get_logger(__name__)
config = get_config()


class VisualRetriever(LoggerMixin):
    """Stores and retrieves visual document assets via CLIP/SigLIP embeddings."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        visual_embedder: Optional[VisualEmbedder] = None,
        table_name: str = "visual_embeddings",
    ):
        self.visual_embedder = visual_embedder or VisualEmbedder()
        if vector_store is not None:
            self.vector_store = vector_store
        else:
            self.vector_store = create_vector_store(
                embedding_dim=self.visual_embedder.embedding_dim,
                table_name=table_name,
            )
            if hasattr(self.vector_store, "initialize"):
                self.vector_store.initialize()

    def index_visual_assets(
        self,
        assets: List[Dict[str, Any]],
        owner_scope: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        """Encode and store visual assets (images / rendered PDF pages)."""
        valid_assets = [a for a in assets if a.get("image_path") and Path(a["image_path"]).exists()]
        if not valid_assets:
            return []

        image_paths = [a["image_path"] for a in valid_assets]
        embeddings = self.visual_embedder.encode_images(image_paths)
        scope = dict(owner_scope or {})
        tenant_prefix = f"{scope.get('tenant_id', 'default')}:{scope.get('owner_id', 'default')}"

        docs: List[Document] = []
        for idx, asset in enumerate(valid_assets):
            doc_id = asset.get("document_id", "doc")
            page = asset.get("page_number", 1)
            ctype = asset.get("content_type", "image")
            chunk_id = f"{tenant_prefix}:vis:{doc_id}:p{page}:{ctype}:{idx}"
            meta = {
                "document_id": doc_id,
                "source_file": asset.get("source_file", "unknown"),
                "page_number": page,
                "content_type": ctype,
                "image_path": asset["image_path"],
                "page_image_path": asset.get("page_image_path") or asset["image_path"],
                "modality": "visual",
                **scope,
            }
            docs.append(
                Document(
                    id=chunk_id,
                    text=asset.get("text") or f"Visual {ctype} on page {page}",
                    embedding=embeddings[idx],
                    metadata=meta,
                )
            )

        return self.vector_store.add_documents(docs)

    def retrieve_by_text(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Text-to-image visual retrieval."""
        if self.vector_store.count == 0:
            return []
        query_emb = self.visual_embedder.encode_text(query)
        return self.vector_store.search(query_emb, top_k=top_k, filter_metadata=filter_metadata)

    def retrieve_by_image(
        self,
        image: Union[str, Path, Image.Image],
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Image-to-image visual similarity retrieval."""
        if self.vector_store.count == 0:
            return []
        img_emb = self.visual_embedder.encode_images(image)
        return self.vector_store.search(img_emb, top_k=top_k, filter_metadata=filter_metadata)

    def retrieve_text_for_image(
        self,
        image: Union[str, Path, Image.Image],
        text_retriever: Any = None,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[SearchResult]]:
        """
        Image-to-text retrieval: finds visually similar pages/figures and
        cross-references matching text chunks from those pages or captions.
        """
        visual_hits = self.retrieve_by_image(image, top_k=top_k, filter_metadata=filter_metadata)
        text_hits: List[SearchResult] = []
        if text_retriever is not None and visual_hits:
            seed_terms = " ".join(
                hit.document.text for hit in visual_hits[:2] if hit.document.text
            ).strip()
            if seed_terms:
                text_hits = text_retriever.retrieve(
                    seed_terms, top_k=top_k, filter_metadata=filter_metadata
                )
        return {"visual_matches": visual_hits, "text_matches": text_hits}


class MultimodalHybridRetriever(LoggerMixin):
    """Fuses text hybrid retrieval and visual retrieval using Reciprocal Rank Fusion."""

    def __init__(
        self,
        text_retriever: Any,
        visual_retriever: Optional[VisualRetriever] = None,
        rrf_k: int = 60,
        visual_top_k: int = 5,
    ):
        self.text_retriever = text_retriever
        self.visual_retriever = visual_retriever
        self.rrf_k = rrf_k
        self.visual_top_k = visual_top_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        text_results = (
            self.text_retriever.retrieve(
                query, top_k=max(top_k, 10), filter_metadata=filter_metadata
            )
            if self.text_retriever is not None
            else []
        )
        visual_results = (
            self.visual_retriever.retrieve_by_text(
                query, top_k=min(top_k, self.visual_top_k), filter_metadata=filter_metadata
            )
            if self.visual_retriever is not None
            else []
        )

        scores: Dict[str, float] = {}
        docs: Dict[str, Document] = {}

        for rank, res in enumerate(text_results, 1):
            did = res.document.id
            docs[did] = res.document
            scores[did] = scores.get(did, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, res in enumerate(visual_results, 1):
            did = res.document.id
            docs[did] = res.document
            scores[did] = scores.get(did, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            SearchResult(document=docs[did], score=score, rank=idx)
            for idx, (did, score) in enumerate(ranked)
        ]
