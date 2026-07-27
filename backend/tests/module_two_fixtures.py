"""Offline fixtures shared by the module-two contract tests.

Nothing in this module talks to Redis, an LLM, or a model runtime.  The queue
is an in-memory recorder and the PDFs are tiny, locally generated fixtures.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pymupdf

from backend.batch_repository import BatchRepository
from backend.batch_service import BatchService, StudentPdfUpload
from backend.repository import MarkingSchemeRepository


PAPER_NUMBER = "PAPER-001"


class FakeQueue:
    """Small RQ-compatible recorder used to verify queue orchestration."""

    def __init__(self, fail_on_calls: set[int] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_on_calls = fail_on_calls or set()

    def enqueue(self, task_name: str, **kwargs: Any) -> str:
        call_number = len(self.calls) + 1
        call = {
            "call_number": call_number,
            "task_name": task_name,
            "kwargs": deepcopy(kwargs),
        }
        self.calls.append(call)
        if call_number in self.fail_on_calls:
            raise RuntimeError("simulated queue outage; internal-token-must-not-leak")
        return f"fake-queue-job-{call_number}"


def write_pdf(path: Path, label: str = "Student answer") -> Path:
    """Write a valid one-page PDF without reading any external fixture."""

    path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    page = document.new_page(width=300, height=200)
    page.insert_text((24, 48), label)
    document.save(path)
    document.close()
    return path


def create_ready_marking_scheme(database_path: Path) -> str:
    """Create the minimum ready scheme needed by module two."""

    repository = MarkingSchemeRepository(database_path)
    repository.initialize()
    source_path = database_path.parent / "marking-scheme.pdf"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(b"%PDF-1.4\n% test fixture\n")
    scheme_id = repository.create_processing_run(
        paper_number=PAPER_NUMBER,
        source_filename="marking-scheme.pdf",
        source_pdf_path=source_path,
    )
    repository.complete(
        scheme_id=scheme_id,
        page_count=1,
        raw_ocr={"engine": "fixture", "pages": []},
        structured=marking_scheme_fixture(),
        status="ready",
    )
    return scheme_id


def create_batch_repository(
    tmp_path: Path,
    *,
    batch_size: int = 2,
) -> tuple[BatchRepository, str, str, Path]:
    """Return an initialized repository, ready batch, scheme id and db path."""

    database_path = tmp_path / "database" / "module-two.sqlite3"
    scheme_id = create_ready_marking_scheme(database_path)
    repository = BatchRepository(database_path)
    repository.initialize()
    batch_id = repository.create_batch(
        paper_number=PAPER_NUMBER,
        marking_scheme_id=scheme_id,
        grade_level="IGCSE Year 11",
        board="Pearson Edexcel",
        batch_size=batch_size,
        teacher_name="Ms Example Teacher",
        class_section="11-A",
    )
    return repository, batch_id, scheme_id, database_path


def register_two_students(
    tmp_path: Path,
    repository: BatchRepository,
    batch_id: str,
) -> list[dict[str, Any]]:
    """Register two valid PDFs through the public intake service."""

    first = write_pdf(tmp_path / "uploads" / "Aisha Student 10001.pdf", "Hamza")
    second = write_pdf(tmp_path / "uploads" / "Bilal Student 10002.pdf", "Bilal")
    return BatchService(repository).register_student_pdfs(
        batch_id,
        [
            StudentPdfUpload(source_filename=first.name, source_pdf_path=first),
            StudentPdfUpload(source_filename=second.name, source_pdf_path=second),
        ],
    )


def marking_scheme_fixture() -> dict[str, Any]:
    return {
        "schema_version": "2.0",
        "paper_number": PAPER_NUMBER,
        "maximum_marks": 8,
        "questions": [
            {
                "question_id": "q-1",
                "question_number": "1",
                "maximum_marks": 5,
                "criteria": [
                    {
                        "criterion_id": "q-1-c1",
                        "description": "Correct method",
                        "marks": 2,
                    },
                    {
                        "criterion_id": "q-1-c2",
                        "description": "Correct result",
                        "marks": 3,
                    },
                ],
            },
            {
                "question_id": "q-2",
                "question_number": "2",
                "maximum_marks": 3,
                "criteria": [
                    {
                        "criterion_id": "q-2-c1",
                        "description": "Accurate graph",
                        "marks": 3,
                    }
                ],
            },
        ],
    }


def grading_result_fixture(
    *,
    student_id: str = "student-fixture-id",
) -> dict[str, Any]:
    return {
        "schema_version": "1.1",
        "student_id": student_id,
        "paper_number": PAPER_NUMBER,
        "questions": [
            {
                "question_id": "q-1",
                "topic": "Calculation and method",
                "awarded_marks": 4,
                "maximum_marks": 5,
                "criteria_results": [
                    {
                        "criterion_id": "q-1-c1",
                        "awarded_marks": 2,
                        "maximum_marks": 2,
                        "evidence": "The substitution is visible on page 1.",
                        "feedback": "Method is correct.",
                        "confidence": "high",
                    },
                    {
                        "criterion_id": "q-1-c2",
                        "awarded_marks": 2,
                        "maximum_marks": 3,
                        "evidence": "The final value has a transcription error.",
                        "feedback": "Check the final arithmetic.",
                        "confidence": "medium",
                    },
                ],
                "feedback": (
                    "The response selects the correct method and shows a valid "
                    "substitution, earning both method marks. The final value "
                    "contains a transcription error, so one accuracy mark is lost."
                ),
                "improvement": (
                    "Recalculate the final line and compare it with the shown "
                    "working before moving to the next question."
                ),
                "flags": [],
            },
            {
                "question_id": "q-2",
                "topic": "Graph construction",
                "awarded_marks": 3,
                "maximum_marks": 3,
                "criteria_results": [
                    {
                        "criterion_id": "q-2-c1",
                        "awarded_marks": 3,
                        "maximum_marks": 3,
                        "evidence": "The plotted line and labels are visible.",
                        "feedback": "Graph is accurate.",
                        "confidence": "high",
                    }
                ],
                "feedback": (
                    "The graph uses the required plotted line and accurate labels, "
                    "so all three marking points are supported. The response is "
                    "complete and clearly attributable to the question."
                ),
                "improvement": (
                    "Maintain the accurate plotting and labelling. Continue checking "
                    "axis scales and units before finalising future graphs."
                ),
                "flags": [],
            },
        ],
        "summary": {
            "awarded_marks": 7,
            "maximum_marks": 8,
            "strengths": ["Method selection", "Graphing"],
            "improvements": ["Check final arithmetic"],
            "flags": [],
        },
        "provenance": {
            "model": "gpt-5.6-terra",
            "prompt_version": "grading-v1",
            "marking_scheme_version": "scheme-v1",
        },
    }
