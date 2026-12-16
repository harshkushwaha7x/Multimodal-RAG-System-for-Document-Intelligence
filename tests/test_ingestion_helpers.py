from pathlib import Path

import pytest

from src.preprocessing.ingestion import make_chunk_id, validate_upload


def test_identical_text_in_two_documents_has_distinct_chunk_ids():
    first = make_chunk_id("document-a", 1, "text", 0, "same opening paragraph")
    second = make_chunk_id("document-b", 1, "text", 0, "same opening paragraph")
    assert first != second


def test_upload_size_and_pdf_signature_validation():
    validate_upload(Path("document.pdf"), b"%PDF-1.7 body", 100)
    with pytest.raises(ValueError):
        validate_upload(Path("document.pdf"), b"not a pdf", 100)
    with pytest.raises(ValueError):
        validate_upload(Path("document.pdf"), b"%PDF" + b"x" * 20, 4)
