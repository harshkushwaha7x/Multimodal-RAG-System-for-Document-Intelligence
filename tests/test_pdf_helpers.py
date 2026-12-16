from pathlib import Path

import pandas as pd

from src.preprocessing.pdf_parser import TableExtractor
from src.preprocessing.ingestion import validate_upload


def test_pdfplumber_table_mapping_preserves_page_numbers(monkeypatch, tmp_path):
    class FakePage:
        def __init__(self, number):
            self.number = number

        def extract_tables(self):
            return [[['header', 'value'], [str(self.number), 'ok']]]

    class FakePdf:
        pages = [FakePage(1), FakePage(2)]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakePdfPlumber:
        @staticmethod
        def open(path):
            return FakePdf()

    extractor = TableExtractor.__new__(TableExtractor)
    extractor.pdfplumber = FakePdfPlumber
    result = extractor._extract_with_pdfplumber(Path(tmp_path / "table.pdf"), "2")
    assert list(result) == [2]
    assert result[2][0].iloc[1, 0] == "2"


def test_pdf_signature_rejects_malformed_content():
    try:
        validate_upload(Path("x.pdf"), b"not-pdf", 1024)
    except ValueError as exc:
        assert "valid PDF" in str(exc)
    else:
        raise AssertionError("malformed PDF was accepted")
