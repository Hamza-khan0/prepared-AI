from __future__ import annotations

from pathlib import Path

import pytest

from backend.batch_service import (
    BatchService,
    BatchValidationError,
    StudentPdfUpload,
)
from backend.student_profiles import StudentFilenameError, parse_student_filename
from backend.tests.module_two_fixtures import (
    PAPER_NUMBER,
    create_batch_repository,
    register_two_students,
    write_pdf,
)


def test_filename_parser_extracts_name_and_registration_number() -> None:
    identity = parse_student_filename("Aisha Student 10001.pdf")

    assert identity.student_name == "Aisha Student"
    assert identity.registration_number == "10001"
    assert identity.source_filename == "Aisha Student 10001.pdf"


def test_filename_parser_accepts_an_explicit_separator_and_alphanumeric_registration() -> None:
    identity = parse_student_filename("Bilal Student - REG-2048.pdf")

    assert identity.student_name == "Bilal Student"
    assert identity.registration_number == "REG-2048"


@pytest.mark.parametrize(
    "filename",
    [
        "Aisha Student.pdf",
        "10001.pdf",
        "Aisha Student !!!.pdf",
        "Aisha Student 10001.docx",
        "../Aisha Student 10001.pdf",
        r"..\Aisha Student 10001.pdf",
        "",
    ],
)
def test_filename_parser_rejects_ambiguous_or_unsafe_names(filename: str) -> None:
    with pytest.raises(StudentFilenameError):
        parse_student_filename(filename)


@pytest.mark.parametrize("upload_count", [1, 3])
def test_batch_registration_requires_exact_declared_cardinality(
    tmp_path: Path,
    upload_count: int,
) -> None:
    repository, batch_id, _, _ = create_batch_repository(tmp_path, batch_size=2)
    uploads = []
    for index in range(upload_count):
        source = write_pdf(
            tmp_path / "uploads" / f"Student {index + 1} REG-{index + 100}.pdf"
        )
        uploads.append(
            StudentPdfUpload(source_filename=source.name, source_pdf_path=source)
        )

    with pytest.raises(BatchValidationError, match="exactly 2"):
        BatchService(repository).register_student_pdfs(batch_id, uploads)

    # Intake is all-or-nothing: a failed validation must not leave half a batch.
    assert repository.list_submissions(batch_id) == []
    assert repository.get_batch(batch_id)["status"] == "collecting"


def test_batch_registration_rejects_duplicate_registration_numbers_atomically(
    tmp_path: Path,
) -> None:
    repository, batch_id, _, _ = create_batch_repository(tmp_path, batch_size=2)
    first = write_pdf(tmp_path / "uploads" / "Aisha Student 10001.pdf")
    second = write_pdf(tmp_path / "uploads" / "Another Student 10001.pdf")

    with pytest.raises(BatchValidationError, match="10001"):
        BatchService(repository).register_student_pdfs(
            batch_id,
            [
                StudentPdfUpload(first.name, first),
                StudentPdfUpload(second.name, second),
            ],
        )

    assert repository.list_submissions(batch_id) == []


def test_successful_batch_persists_complete_student_profile_json(
    tmp_path: Path,
) -> None:
    repository, batch_id, _, database_path = create_batch_repository(
        tmp_path,
        batch_size=2,
    )

    submissions = register_two_students(tmp_path, repository, batch_id)

    assert len(submissions) == 2
    assert repository.get_batch(batch_id)["status"] == "ready"
    first = next(
        item
        for item in submissions
        if item["profile"]["registration_number"] == "10001"
    )
    profile = first["profile"]
    assert profile == {
        "schema_version": "1.0",
        "student_id": first["student_id"],
        "student_name": "Aisha Student",
        "registration_number": "10001",
        "batch_id": batch_id,
        "paper_number": PAPER_NUMBER,
        "grade_level": "IGCSE Year 11",
        "board": "Pearson Edexcel",
        "teacher_name": "Ms Example Teacher",
        "class_section": "11-A",
        "source_filename": "Aisha Student 10001.pdf",
    }

    # Reopening the repository proves that the profile came from SQLite rather
    # than only from transient service memory.
    from backend.batch_repository import BatchRepository

    reopened = BatchRepository(database_path)
    reopened.initialize()
    stored = reopened.get_submission(first["id"])
    assert stored["profile"] == profile
    assert Path(stored["source_pdf_path"]).name == "Aisha Student 10001.pdf"
