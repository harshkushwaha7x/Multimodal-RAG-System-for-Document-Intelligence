"""Pure helpers shared by PDF/image ingestion and regression tests."""
import hashlib
from pathlib import Path


def make_chunk_id(document_id: str, page: int, content_type: str, index: int, text: str) -> str:
    """Create a deterministic ID that remains unique across documents/pages."""
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    safe_type = "".join(char if char.isalnum() else "_" for char in content_type)
    return f"{document_id}-p{page}-{safe_type}-{index}-{content_hash}"


def validate_upload(path: Path, content: bytes, max_bytes: int) -> None:
    """Validate size and basic magic bytes before expensive parsing."""
    if len(content) > max_bytes:
        raise ValueError("uploaded file exceeds the configured size limit")
    suffix = path.suffix.lower()
    if suffix == ".pdf" and not content.lstrip().startswith(b"%PDF"):
        raise ValueError("file content is not a valid PDF")
