"""Orchestration service for the marking-scheme processing module."""

from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path
from typing import BinaryIO, Protocol

from .models.marking_scheme_parser import MarkingSchemeParser
from .models.pdf_to_image import PdfToImageConverter
from .repository import MarkingSchemeRepository


PAPER_NUMBER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:-]{0,79}$")


class DocumentExtractor(Protocol):
    def extract(self, pages: list) -> dict: ...


class ProcessingError(RuntimeError):
    """A safe error that may be returned to the module-test interface."""


class MarkingSchemeService:
    def __init__(
        self,
        repository: MarkingSchemeRepository,
        converter: PdfToImageConverter,
        extractor: DocumentExtractor,
        parser: MarkingSchemeParser,
        artifact_root: Path,
        maximum_upload_mb: int = 50,
    ) -> None:
        self.repository = repository
        self.converter = converter
        self.extractor = extractor
        self.parser = parser
        self.artifact_root = artifact_root
        self.maximum_upload_bytes = maximum_upload_mb * 1024 * 1024

    @staticmethod
    def validate_paper_number(paper_number: str) -> str:
        cleaned = paper_number.strip()
        if (
            not PAPER_NUMBER_PATTERN.fullmatch(cleaned)
            or ".." in cleaned
            or "//" in cleaned
        ):
            raise ProcessingError(
                "Paper number must be 1-80 characters using letters, numbers, "
                "dots, colons, slashes, dashes, or underscores."
            )
        return cleaned

    def process(self, paper_number: str, source_filename: str, source: BinaryIO) -> dict:
        paper_number = self.validate_paper_number(paper_number)
        if not source_filename.lower().endswith(".pdf"):
            raise ProcessingError("Please upload a PDF marking scheme.")

        run_token = str(uuid.uuid4())
        run_directory = self.artifact_root / "marking_schemes" / run_token
        source_directory = run_directory / "source"
        page_directory = run_directory / "pages"
        source_directory.mkdir(parents=True, exist_ok=False)
        source_path = source_directory / "marking-scheme.pdf"

        with source_path.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
        if source_path.stat().st_size > self.maximum_upload_bytes:
            raise ProcessingError(
                f"The PDF exceeds the {self.maximum_upload_bytes // (1024 * 1024)} MB upload limit."
            )
        if source_path.stat().st_size < 5 or source_path.read_bytes()[:5] != b"%PDF-":
            raise ProcessingError("The uploaded file does not contain a valid PDF header.")

        scheme_id = self.repository.create_processing_run(
            paper_number=paper_number,
            source_filename=Path(source_filename).name,
            source_pdf_path=source_path.resolve(),
        )
        self.repository.add_artifact(scheme_id, "source_pdf", str(source_path.resolve()))

        try:
            self.repository.set_status(scheme_id, "converting")
            pages = self.converter.convert(source_path, page_directory)
            for page in pages:
                self.repository.add_artifact(
                    scheme_id,
                    "rendered_page",
                    page.image_path,
                    page.page_number,
                    {"width": page.width, "height": page.height},
                )

            self.repository.set_status(scheme_id, "ocr_processing")
            if hasattr(self.extractor, "extract_document"):
                raw_ocr = self.extractor.extract_document(source_path, pages)
            else:
                raw_ocr = self.extractor.extract(pages)
            self.repository.set_status(scheme_id, "structuring")
            structured = self.parser.parse(paper_number, raw_ocr)
            self.repository.set_status(scheme_id, "validating")
            completion_status = "ready" if structured["validation"]["is_valid"] else "needs_review"
            self.repository.complete(
                scheme_id,
                len(pages),
                raw_ocr,
                structured,
                status=completion_status,
            )
            result = self.repository.get_latest(paper_number)
            if result is None:  # pragma: no cover - guards against storage corruption
                raise ProcessingError("Processing completed but the result could not be loaded.")
            return result
        except Exception as exc:
            if isinstance(exc, ProcessingError):
                self.repository.fail(scheme_id, str(exc))
                raise
            safe_message = (
                "Marking-scheme processing failed. Review the server-side "
                "diagnostics and retry the upload."
            )
            self.repository.fail(scheme_id, safe_message)
            raise ProcessingError(safe_message) from exc
