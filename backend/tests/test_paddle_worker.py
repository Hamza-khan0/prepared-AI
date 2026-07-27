from __future__ import annotations

from pathlib import Path

from backend.batch_service import BatchService, StudentPdfUpload
from backend.models.pdf_to_image import PdfToImageConverter
from backend.tests.module_two_fixtures import (
    create_batch_repository,
    write_pdf,
)
from backend.workers import SubmissionProcessor


def test_submission_processor_publishes_only_complete_paper_pages(
    tmp_path: Path,
) -> None:
    repository, batch_id, _, _ = create_batch_repository(
        tmp_path,
        batch_size=1,
    )
    pdf = write_pdf(
        tmp_path / "uploads" / "Aisha Student 10001.pdf",
        "Student answer",
    )
    registered = BatchService(repository).register_student_pdfs(
        batch_id,
        [
            StudentPdfUpload(
                source_filename=pdf.name,
                source_pdf_path=pdf,
            )
        ],
    )
    submission_id = str(registered[0]["id"])

    outcome = SubmissionProcessor(
        repository,
        artifact_root=tmp_path / "artifacts",
        converter=PdfToImageConverter(dpi=72, maximum_pages=10),
    ).process(submission_id)

    assert outcome.status == "ready_for_grading"
    assert outcome.page_count == 1
    assert outcome.region_count == 0
    assert outcome.unmapped_region_count == 0
    artifacts = repository.list_submission_artifacts(submission_id)
    artifact_types = [item["artifact_type"] for item in artifacts]
    assert "page" in artifact_types
    assert "ocr_json" not in artifact_types
    assert "text" not in artifact_types
    assert "diagram" not in artifact_types
    assert "answer_space" not in artifact_types
    pages = [item for item in artifacts if item["artifact_type"] == "page"]
    assert len(pages) == 1
    assert Path(pages[0]["file_path"]).is_file()
    assert pages[0]["metadata"]["source"] == "complete_rendered_page"
    assert repository.get_submission(submission_id)["status"] == (
        "ready_for_grading"
    )
