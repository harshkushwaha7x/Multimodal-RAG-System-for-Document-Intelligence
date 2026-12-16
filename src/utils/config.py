"""
Configuration module for Multimodal RAG System.
Centralized settings using Pydantic for validation.
"""

from pathlib import Path
from typing import Literal, Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PathConfig(BaseSettings):
    """File and directory paths."""

    base_dir: Path = Path(__file__).parent.parent.parent
    data_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent.parent / "data")
    models_dir: Path = Field(
        default_factory=lambda: Path(__file__).parent.parent.parent / "artifacts" / "models"
    )
    logs_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent.parent / "logs")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


class EmbeddingConfig(BaseSettings):
    """Embedding model configuration."""

    model_config = SettingsConfigDict(protected_namespaces=(), extra="ignore")

    model_name: str = Field(
        default="sentence-transformers/all-mpnet-base-v2",
        validation_alias=AliasChoices("EMBEDDING_MODEL", "embedding_model"),
    )
    embedding_dim: int = Field(
        default=768,
        validation_alias=AliasChoices("EMBEDDING_DIM", "embedding_dim"),
    )
    reduced_dim: int = 256
    batch_size: int = 32
    max_seq_length: int = 512
    use_fp16: bool = True
    normalize_embeddings: bool = True
    device: str = Field(
        default="cuda",
        validation_alias=AliasChoices("DEVICE", "device"),
    )  # "cuda" or "cpu"


class VisualEmbeddingConfig(BaseSettings):
    """Visual embedding and PDF page rendering configuration."""

    model_config = SettingsConfigDict(protected_namespaces=(), extra="ignore")

    enable_visual_retrieval: bool = Field(
        default=True,
        validation_alias=AliasChoices("ENABLE_VISUAL_RETRIEVAL", "enable_visual_retrieval"),
    )
    model_name: str = Field(
        default="openai/clip-vit-base-patch32",
        validation_alias=AliasChoices("VISUAL_EMBEDDING_MODEL", "visual_model_name"),
    )
    embedding_dim: int = Field(
        default=512,
        validation_alias=AliasChoices("VISUAL_EMBEDDING_DIM", "visual_embedding_dim"),
    )
    render_pdf_pages: bool = Field(
        default=True,
        validation_alias=AliasChoices("RENDER_PDF_PAGES", "render_pdf_pages"),
    )
    page_dpi: int = Field(
        default=150,
        validation_alias=AliasChoices("VISUAL_PAGE_DPI", "page_dpi"),
    )


class ChunkingConfig(BaseSettings):
    """Text chunking configuration."""

    chunk_size: int = 500
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    max_chunk_size: int = 800
    separator: str = "\n\n"


class RetrievalConfig(BaseSettings):
    """Retrieval configuration."""

    top_k: int = 20
    final_k: int = 5
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    rrf_k: int = 60
    similarity_threshold: float = 0.5
    enable_reranking: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    candidate_k: int = 20
    enable_query_expansion: bool = False
    enable_hyde: bool = False

    # BM25 parameters
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


class LLMConfig(BaseSettings):
    """LLM configuration."""

    model_config = SettingsConfigDict(protected_namespaces=(), extra="ignore")

    provider: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_PROVIDER", "provider"),
    )
    model_name: str = Field(
        default="google/flan-t5-base",
        validation_alias=AliasChoices("LLM_MODEL", "model_name"),
    )
    max_new_tokens: int = Field(
        default=512,
        validation_alias=AliasChoices("LLM_MAX_TOKENS", "max_new_tokens"),
    )
    temperature: float = Field(
        default=0.3,
        validation_alias=AliasChoices("LLM_TEMPERATURE", "temperature"),
    )
    top_p: float = 0.9
    do_sample: bool = True
    context_window: int = 4096
    timeout_seconds: float = Field(
        default=60.0,
        validation_alias=AliasChoices("LLM_TIMEOUT_SECONDS", "timeout_seconds"),
    )
    max_retries: int = Field(
        default=2,
        validation_alias=AliasChoices("LLM_MAX_RETRIES", "max_retries"),
    )
    fallback_providers: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_FALLBACK_PROVIDERS", "fallback_providers"),
    )

    # Alternative models (open models that don't require auth)
    available_models: list = [
        "google/flan-t5-base",
        "google/flan-t5-large",
        "google/flan-t5-xl",
        "MBZUAI/LaMini-Flan-T5-248M",
        "facebook/opt-1.3b",
    ]


class DatabaseConfig(BaseSettings):
    """Database configuration."""

    model_config = SettingsConfigDict(extra="ignore")

    backend: Literal["postgres", "faiss"] = Field(
        default="postgres",
        validation_alias=AliasChoices("VECTOR_STORE_BACKEND", "DATABASE_BACKEND", "backend"),
    )

    # PostgreSQL
    pg_host: str = Field(
        default="localhost",
        validation_alias=AliasChoices("POSTGRES_HOST", "PG_HOST", "pg_host"),
    )
    pg_port: int = Field(
        default=5432,
        validation_alias=AliasChoices("POSTGRES_PORT", "PG_PORT", "pg_port"),
    )
    pg_database: str = Field(
        default="rag_db",
        validation_alias=AliasChoices("POSTGRES_DB", "PG_DATABASE", "pg_database"),
    )
    pg_user: str = Field(
        default="rag_user",
        validation_alias=AliasChoices("POSTGRES_USER", "PG_USER", "pg_user"),
    )
    pg_password: str = Field(
        default="rag_password",
        validation_alias=AliasChoices("POSTGRES_PASSWORD", "PG_PASSWORD", "pg_password"),
    )
    database_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("DATABASE_URL", "database_url"),
    )

    # pgvector
    index_type: Literal["ivfflat", "hnsw"] = "hnsw"
    num_lists: int = 100
    probes: int = 10

    # FAISS
    use_faiss: bool = Field(
        default=False,
        validation_alias=AliasChoices("USE_FAISS", "use_faiss"),
    )
    faiss_index_type: Literal["flat", "ivf", "hnsw"] = "ivf"
    faiss_nlist: int = 100
    faiss_nprobe: int = 10

    @property
    def effective_backend(self) -> Literal["postgres", "faiss"]:
        if self.use_faiss:
            return "faiss"
        return self.backend


class EvaluationConfig(BaseSettings):
    """Evaluation configuration."""

    # Retrieval metrics
    retrieval_k_values: list = [1, 3, 5, 10, 20]

    # Generation metrics
    rouge_types: list = ["rouge1", "rouge2", "rougeL"]
    bertscore_model: str = "microsoft/deberta-xlarge-mnli"

    # Hallucination detection
    hallucination_threshold: float = 0.7
    entailment_model: str = "microsoft/deberta-large-mnli"


class MLflowConfig(BaseSettings):
    """MLflow configuration."""

    tracking_uri: str = "mlruns"
    experiment_name: str = "multimodal-rag"
    artifact_location: Optional[str] = None


class Config(BaseSettings):
    """Main configuration class."""

    paths: PathConfig = Field(default_factory=PathConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    visual: VisualEmbeddingConfig = Field(default_factory=VisualEmbeddingConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)

    # General
    seed: int = 42
    debug: bool = False
    environment: str = "development"


# Global config instance
config = Config()


def get_config() -> Config:
    """Get the global configuration instance."""
    return config
