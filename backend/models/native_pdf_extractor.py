"""Layout-preserving extraction for born-digital marking-scheme PDFs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover - compatibility with older PyMuPDF
    import fitz  # type: ignore[no-redef]

from .pdf_to_image import PdfPage


class NativePdfExtractor:
    """Extract text lines, coordinates, and table cells without raster OCR."""

    minimum_page_characters = 20
    minimum_document_characters = 200
    minimum_text_page_coverage = 0.5

    @staticmethod
    def _text_lines(page: Any) -> list[dict[str, Any]]:
        lines: list[dict[str, Any]] = []
        page_dict = page.get_text("dict", sort=True)
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for source_line in block.get("lines", []):
                text = "".join(span.get("text", "") for span in source_line.get("spans", [])).strip()
                if not text:
                    continue
                lines.append(
                    {
                        "line_number": len(lines) + 1,
                        "text": text,
                        "bounding_box": [round(value, 2) for value in source_line.get("bbox", ())],
                    }
                )
        return lines

    @staticmethod
    def _tables(page: Any) -> list[dict[str, Any]]:
        extracted_tables: list[dict[str, Any]] = []
        for table_number, table in enumerate(page.find_tables().tables, start=1):
            rows: list[dict[str, Any]] = []
            for row_number, row in enumerate(table.rows, start=1):
                cells: list[dict[str, Any] | None] = []
                for cell in row.cells:
                    if cell is None:
                        cells.append(None)
                        continue
                    cells.append(
                        {
                            "text": page.get_textbox(cell).strip(),
                            "bounding_box": [round(value, 2) for value in cell],
                        }
                    )
                rows.append({"row_number": row_number, "cells": cells})
            extracted_tables.append(
                {
                    "table_number": table_number,
                    "bounding_box": [round(value, 2) for value in table.bbox],
                    "column_count": table.col_count,
                    "row_count": table.row_count,
                    "rows": rows,
                }
            )
        return extracted_tables

    def extract(self, pdf_path: Path, rendered_pages: list[PdfPage]) -> dict[str, Any]:
        rendered_by_number = {page.page_number: page.image_path for page in rendered_pages}
        document = fitz.open(pdf_path)
        try:
            pages: list[dict[str, Any]] = []
            text_pages = 0
            total_characters = 0
            total_tables = 0

            for page_index in range(document.page_count):
                page = document.load_page(page_index)
                page_number = page_index + 1
                text = page.get_text("text", sort=False).strip()
                lines = self._text_lines(page)
                tables = self._tables(page)
                character_count = len("".join(text.split()))
                total_characters += character_count
                total_tables += len(tables)
                if character_count >= self.minimum_page_characters:
                    text_pages += 1
                pages.append(
                    {
                        "page_number": page_number,
                        "image_path": rendered_by_number.get(page_number),
                        "text": text,
                        "lines": lines,
                        "tables": tables,
                        "native_character_count": character_count,
                    }
                )

            page_count = max(1, document.page_count)
            coverage = text_pages / page_count
            usable = (
                total_characters >= self.minimum_document_characters
                and coverage >= self.minimum_text_page_coverage
            )
            return {
                "engine": "pymupdf-native",
                "model": None,
                "pages": pages,
                "quality": {
                    "usable": usable,
                    "text_page_coverage": round(coverage, 4),
                    "text_pages": text_pages,
                    "page_count": document.page_count,
                    "total_characters": total_characters,
                    "detected_tables": total_tables,
                },
            }
        finally:
            document.close()


class HybridDocumentExtractor:
    """Prefer lossless PDF extraction and invoke TrOCR only for scanned PDFs."""

    def __init__(self, native_extractor: NativePdfExtractor, ocr_extractor: Any) -> None:
        self.native_extractor = native_extractor
        self.ocr_extractor = ocr_extractor

    def extract_document(self, pdf_path: Path, pages: list[PdfPage]) -> dict[str, Any]:
        native_result = self.native_extractor.extract(pdf_path, pages)
        if native_result["quality"]["usable"]:
            return native_result

        ocr_result = self.ocr_extractor.extract(pages)
        ocr_result["native_text_quality"] = native_result["quality"]
        ocr_result["extraction_strategy"] = "trocr_scan_fallback"
        return ocr_result
