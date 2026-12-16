import pytest
from fastapi import HTTPException

from src.api import auth
from src.preprocessing.ingestion import extract_document_sources
from src.preprocessing.pdf_parser import DocumentContent, PageContent


def test_authentication_disabled_is_explicitly_local_only(monkeypatch):
    monkeypatch.delenv("AUTH_ENABLED", raising=False)
    monkeypatch.setenv("ENVIRONMENT", "development")
    assert auth.require_auth().user_id == "development"


def test_production_requires_auth_and_does_not_store_plaintext_key(monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-jwt-secret")
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key")
    monkeypatch.setattr(auth, "_auth", None)

    with pytest.raises(HTTPException) as error:
        auth.require_auth()
    assert error.value.status_code == 401

    configured = auth.get_auth()
    assert configured.users["admin"].api_key == ""
    assert auth.require_auth(x_api_key="test-admin-key").role == "admin"


def test_rate_limiter_is_used_as_a_real_dependency():
    limiter = auth.RateLimiter(requests_per_minute=1, requests_per_hour=1)
    assert limiter.is_allowed("user") is True
    assert limiter.is_allowed("user") is False


def test_ocr_replaces_poor_native_text_and_skips_good_pages(monkeypatch, tmp_path):
    class FakeTableExtractor:
        def table_to_text(self, table):
            return ""

    class FakeParser:
        def __init__(self, extract_tables=True):
            self.table_extractor = FakeTableExtractor()

        def parse(self, path):
            return DocumentContent(
                source_file=str(path),
                total_pages=2,
                pages=[
                    PageContent(page_number=1, text="bad"),
                    PageContent(
                        page_number=2,
                        text="This page already contains enough reliable native text for indexing.",
                    ),
                ],
                metadata={},
            )

    class FakeOCR:
        pages = None

        def ocr_pdf(self, path, pages):
            self.pages = pages
            return [{"page": 1, "text": "OCR recovered the complete page content."}]

    class FakeImages:
        def __init__(self, *args, **kwargs):
            pass

        def extract_images(self, path):
            return []

    import src.preprocessing.pdf_parser as parser_module

    ocr = FakeOCR()
    monkeypatch.setattr(parser_module, "PDFParser", FakeParser)
    monkeypatch.setattr(parser_module, "OCRProcessor", lambda: ocr)
    monkeypatch.setattr(parser_module, "ImageExtractor", FakeImages)

    result = extract_document_sources(tmp_path / "document.pdf", "document.pdf")

    assert ocr.pages == [1]
    assert result[0][0] == "OCR recovered the complete page content."
    assert result[0][1]["content_type"] == "ocr"
    assert result[1][0].startswith("This page already contains")
    assert result[1][1]["content_type"] == "text"
