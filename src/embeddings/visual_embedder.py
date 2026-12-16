"""
Visual Embedding Module for Multimodal Document Retrieval.

Supports CLIP and SigLIP vision-language encoders to project both document
images/rendered PDF pages and natural-language queries into a shared vector
space for text-to-image, image-to-image, and image-to-text retrieval.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np
from PIL import Image

from ..utils import LoggerMixin, get_config, get_logger

logger = get_logger(__name__)
config = get_config()


class VisualEmbedder(LoggerMixin):
    """Vision-language embedder supporting CLIP and SigLIP models."""

    AVAILABLE_MODELS: Dict[str, int] = {
        "openai/clip-vit-base-patch32": 512,
        "openai/clip-vit-large-patch14": 768,
        "google/siglip-base-patch16-224": 768,
        "google/siglip-so400m-patch14-384": 1152,
    }

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
        encode_image_fn: Optional[Callable[[List[Image.Image]], np.ndarray]] = None,
        encode_text_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
        embedding_dim: Optional[int] = None,
    ):
        self.model_name = model_name or getattr(
            getattr(config, "visual", None), "model_name", "openai/clip-vit-base-patch32"
        )
        self.device = device or config.embedding.device
        self.normalize_embeddings = normalize_embeddings
        self._encode_image_fn = encode_image_fn
        self._encode_text_fn = encode_text_fn
        self.embedding_dim = int(
            embedding_dim
            or self.AVAILABLE_MODELS.get(
                self.model_name,
                getattr(getattr(config, "visual", None), "embedding_dim", 512),
            )
        )
        self.model = None
        self.processor = None

    def _is_siglip(self) -> bool:
        return "siglip" in self.model_name.lower()

    def _load_model(self) -> None:
        if self.model is not None or (
            self._encode_image_fn is not None and self._encode_text_fn is not None
        ):
            return

        import torch
        from transformers import AutoModel, AutoProcessor

        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"

        self.logger.info(f"Loading visual embedding model: {self.model_name}")
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

        proj_dim = getattr(getattr(self.model, "config", None), "projection_dim", None)
        if proj_dim is not None:
            self.embedding_dim = int(proj_dim)

    @staticmethod
    def _load_pil(item: Union[str, Path, Image.Image]) -> Image.Image:
        if isinstance(item, Image.Image):
            return item.convert("RGB")
        with Image.open(Path(item)) as img:
            return img.convert("RGB")

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            norm = np.linalg.norm(vectors)
            return vectors / norm if norm > 0 else vectors
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return vectors / norms

    def encode_images(
        self, images: Union[str, Path, Image.Image, List[Union[str, Path, Image.Image]]]
    ) -> np.ndarray:
        """Encode one or more images into L2-normalized visual vectors."""
        single = not isinstance(images, list)
        items = [images] if single else images
        if not items:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        pil_images = [self._load_pil(item) for item in items]

        if self._encode_image_fn is not None:
            vecs = np.asarray(self._encode_image_fn(pil_images), dtype=np.float32)
        else:
            self._load_model()
            import torch

            inputs = self.processor(images=pil_images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feats = self.model.get_image_features(**inputs)
            vecs = feats.detach().cpu().numpy().astype(np.float32)

        if self.normalize_embeddings:
            vecs = self._l2_normalize(vecs)
        return vecs[0] if single else vecs

    def encode_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Encode natural-language queries into the shared visual-semantic space."""
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        if self._encode_text_fn is not None:
            vecs = np.asarray(self._encode_text_fn(items), dtype=np.float32)
        else:
            self._load_model()
            import torch

            kwargs: Dict = {"text": items, "return_tensors": "pt", "padding": True}
            if not self._is_siglip():
                kwargs["truncation"] = True
            inputs = self.processor(**kwargs)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feats = self.model.get_text_features(**inputs)
            vecs = feats.detach().cpu().numpy().astype(np.float32)

        if self.normalize_embeddings:
            vecs = self._l2_normalize(vecs)
        return vecs[0] if single else vecs

    def similarity(self, query_embedding: np.ndarray, target_embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between query and target embeddings."""
        q = self._l2_normalize(query_embedding)
        t = self._l2_normalize(target_embeddings)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        return np.dot(q, t.T)
