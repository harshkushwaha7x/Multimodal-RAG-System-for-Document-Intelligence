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
    image_signatures = {
        ".png": b"\x89PNG\r\n\x1a\n",
        ".jpg": b"\xff\xd8\xff",
        ".jpeg": b"\xff\xd8\xff",
        ".tif": (b"II*\x00", b"MM\x00*"),
        ".tiff": (b"II*\x00", b"MM\x00*"),
    }
    signature = image_signatures.get(suffix)
    if signature and not (
        content.startswith(signature)
        if isinstance(signature, bytes)
        else any(content.startswith(value) for value in signature)
    ):
        raise ValueError("file content is not a valid image")


def extract_document_sources(path: Path, filename: str) -> list:
    """Shared PDF/image extraction used by both FastAPI and Gradio."""
    from .cv_pipeline import CVPipeline
    from .pdf_parser import ImageExtractor, OCRProcessor, PDFParser

    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        result = CVPipeline().process_image(path)
        return (
            [(result.text, {"page_number": 1, "content_type": "ocr_image"})] if result.text else []
        )

    parser = PDFParser(extract_tables=True)
    parsed = parser.parse(path)
    weak_pages = [page.page_number for page in parsed.pages if _needs_ocr(page.text)]
    ocr_pages = {}
    if weak_pages:
        ocr_pages = {
            row["page"]: row
            for row in OCRProcessor().ocr_pdf(path, pages=weak_pages)
            if row.get("text")
        }
    sources = []
    for page in parsed.pages:
        native_text = page.text.strip()
        ocr_result = ocr_pages.get(page.page_number, {})
        ocr_text = ocr_result.get("text", "")
        page_text = (
            ocr_text if _text_quality(ocr_text) > _text_quality(native_text) else native_text
        )
        if page_text:
            sources.append(
                (
                    page_text,
                    {
                        "page_number": page.page_number,
                        "content_type": "ocr" if page_text == ocr_text else "text",
                    },
                )
            )
        for table_index, table in enumerate(page.tables, 1):
            table_text = parser.table_extractor.table_to_text(table)
            if table_text:
                sources.append(
                    (
                        table_text,
                        {
                            "page_number": page.page_number,
                            "content_type": "table",
                            "table_id": table_index,
                        },
                    )
                )
    try:
        image_extractor = ImageExtractor(
            output_dir=Path("artifacts") / "images" / path.stem,
            generate_captions=True,
        )
        for image in image_extractor.extract_images(path):
            image_text = image_extractor.image_to_text(image)
            if image_text:
                sources.append(
                    (
                        image_text,
                        {
                            "page_number": image["page"],
                            "content_type": "image",
                            "image_path": image["path"],
                            "source_file": filename,
                        },
                    )
                )
    except Exception:
        # Image captioning is optional and must not make PDF text ingestion fail.
        pass
    return sources


def _text_quality(text: str) -> int:
    """Estimate useful extracted text without invoking OCR."""
    return sum(character.isalnum() for character in text)


def _needs_ocr(text: str) -> bool:
    """Select only pages whose native extraction is too weak to trust."""
    normalized = " ".join(text.split())
    return len(normalized) < 40 or _text_quality(normalized) < 25
