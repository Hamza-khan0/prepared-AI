from io import BytesIO
from pathlib import Path

import pymupdf
import pytest

from backend.models.marking_scheme_parser import MarkingSchemeParser
from backend.models.pdf_to_image import PdfToImageConverter
from backend.repository import MarkingSchemeRepository
from backend.service import MarkingSchemeService, ProcessingError


class FakeExtractor:
    def extract(self, pages: list) -> dict:
        return {
            "engine": "fake-trocr",
            "model": "fixture",
            "pages": [
                {
                    "page_number": page.page_number,
                    "image_path": page.image_path,
                    "text": "1 Expected answer [5]",
                    "lines": [
                        {
                            "line_number": 1,
                            "text": "1 Expected answer [5]",
                            "bounding_box": [0, 0, 100, 20],
                        }
                    ],
                }
                for page in pages
            ],
        }


class FailingExtractor:
    def extract(self, pages: list) -> dict:
        raise RuntimeError(
            r"C:\private\student-data\scheme.pdf internal-token-must-not-leak"
        )


def pdf_bytes() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=300, height=200)
    page.insert_text((20, 40), "1 Expected answer [5]")
    content = document.tobytes()
    document.close()
    return content


def test_service_persists_structured_json_and_artifacts(tmp_path: Path) -> None:
    repository = MarkingSchemeRepository(tmp_path / "database" / "test.sqlite3")
    repository.initialize()
    service = MarkingSchemeService(
        repository=repository,
        converter=PdfToImageConverter(dpi=144, maximum_pages=5),
        extractor=FakeExtractor(),
        parser=MarkingSchemeParser(),
        artifact_root=tmp_path / "artifacts",
    )

    result = service.process("SCIENCE-7", "scheme.pdf", BytesIO(pdf_bytes()))

    assert result["status"] == "needs_review"
    assert result["page_count"] == 1
    assert result["structured_scheme"]["questions"][0]["maximum_marks"] == 5
    assert repository.get_latest("SCIENCE-7")["structured_scheme"]["paper_number"] == "SCIENCE-7"


def test_service_accepts_official_paper_codes_with_a_slash() -> None:
    assert MarkingSchemeService.validate_paper_number("4PH1/2PR") == "4PH1/2PR"


@pytest.mark.parametrize("paper_number", ["../4PH1", "4PH1//2PR"])
def test_service_rejects_unsafe_paper_number_sequences(
    paper_number: str,
) -> None:
    with pytest.raises(ProcessingError):
        MarkingSchemeService.validate_paper_number(paper_number)


def test_service_does_not_expose_unexpected_internal_errors(
    tmp_path: Path,
) -> None:
    repository = MarkingSchemeRepository(tmp_path / "database" / "test.sqlite3")
    repository.initialize()
    service = MarkingSchemeService(
        repository=repository,
        converter=PdfToImageConverter(dpi=144, maximum_pages=5),
        extractor=FailingExtractor(),
        parser=MarkingSchemeParser(),
        artifact_root=tmp_path / "artifacts",
    )

    with pytest.raises(ProcessingError) as error:
        service.process(
            "SCIENCE-7",
            "scheme.pdf",
            BytesIO(pdf_bytes()),
        )

    assert "student-data" not in str(error.value)
    assert "internal-token" not in str(error.value)
    stored = repository.get_latest("SCIENCE-7")
    assert stored is not None
    assert "student-data" not in str(stored["error_message"])
