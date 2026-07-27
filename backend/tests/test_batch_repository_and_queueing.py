from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.batch_repository import (
    BatchRepository,
    InvalidStateTransitionError,
)
from backend.batch_service import BatchService, StudentPdfUpload
from backend.queueing import BatchQueueOrchestrator
from backend.repository import MarkingSchemeRepository
from backend.tests.module_two_fixtures import (
    FakeQueue,
    create_batch_repository,
    grading_result_fixture,
    marking_scheme_fixture,
    register_two_students,
    write_pdf,
)


def test_additive_hybrid_columns_migrate_an_existing_module_two_schema(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "legacy-module-two.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE batches (
                id TEXT PRIMARY KEY,
                marking_scheme_id TEXT,
                created_at TEXT
            );
            CREATE TABLE submissions (
                id TEXT PRIMARY KEY,
                batch_id TEXT,
                status TEXT,
                created_at TEXT
            );
            CREATE TABLE submission_artifacts (
                id TEXT PRIMARY KEY,
                submission_id TEXT,
                page_number INTEGER,
                ordinal INTEGER
            );
            CREATE TABLE grading_jobs (
                id TEXT PRIMARY KEY,
                batch_id TEXT,
                submission_id TEXT,
                marking_scheme_id TEXT,
                status TEXT,
                prompt_version TEXT,
                model_id TEXT,
                prompt_hash TEXT
            );
            CREATE TABLE grading_attempts (
                id TEXT PRIMARY KEY,
                provider_batch_id TEXT
            );
            CREATE TABLE grading_results (
                id TEXT PRIMARY KEY
            );
            CREATE TABLE provider_batches (
                id TEXT PRIMARY KEY,
                batch_id TEXT,
                prompt_version TEXT,
                model_id TEXT,
                run_number INTEGER
            );
            """
        )

    BatchRepository(database_path).initialize()

    with sqlite3.connect(database_path) as connection:
        grading_job_columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(grading_jobs)"
            )
        }
        result_columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(grading_results)"
            )
        }
        candidate_table = connection.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name = 'grading_candidates'
            """
        ).fetchone()
        route_index = connection.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'index' AND name = 'idx_grading_jobs_route'
            """
        ).fetchone()

    assert {
        "route",
        "parent_job_id",
        "reasoning_effort",
        "policy_version",
        "escalation_reason_json",
    } <= grading_job_columns
    assert {
        "selected_candidate_id",
        "requires_review",
        "selection_json",
    } <= result_columns
    assert candidate_table == ("grading_candidates",)
    assert route_index == ("idx_grading_jobs_route",)


def test_batch_uses_extracted_canonical_paper_number_not_upload_alias(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "canonical-paper.sqlite3"
    source_pdf = write_pdf(tmp_path / "scheme.pdf", "Mark scheme")
    marking_repository = MarkingSchemeRepository(database_path)
    marking_repository.initialize()
    scheme_id = marking_repository.create_processing_run(
        paper_number="upload-alias",
        source_filename=source_pdf.name,
        source_pdf_path=source_pdf,
    )
    structured = marking_scheme_fixture()
    structured["paper_number"] = "4PH1/2PR"
    marking_repository.complete(
        scheme_id,
        1,
        {"engine": "fixture", "pages": []},
        structured,
        status="ready",
    )
    repository = BatchRepository(database_path)
    repository.initialize()

    batch_id = repository.create_batch(
        paper_number="upload-alias",
        marking_scheme_id=scheme_id,
        grade_level="IGCSE Year 11",
        board="Pearson Edexcel",
        batch_size=1,
        teacher_name="Ms Example Teacher",
        class_section="11-A",
    )

    assert repository.get_batch(batch_id)["paper_number"] == "4PH1/2PR"
    stored_scheme = repository.get_marking_scheme(scheme_id)
    assert stored_scheme["paper_number"] == "4PH1/2PR"
    assert stored_scheme["upload_reference"] == "upload-alias"


def _advance_to_ready_for_grading(
    repository: BatchRepository,
    submission_id: str,
) -> None:
    for status in ("validating", "converting", "cropping", "ready_for_grading"):
        repository.transition_submission(submission_id, status)


def test_sqlite_submission_state_machine_accepts_only_ordered_transitions(
    tmp_path: Path,
) -> None:
    repository, batch_id, _, database_path = create_batch_repository(tmp_path)
    submission = register_two_students(tmp_path, repository, batch_id)[0]

    assert repository.get_submission(submission["id"])["status"] == "uploaded"
    with pytest.raises(InvalidStateTransitionError):
        repository.transition_submission(submission["id"], "cropping")

    _advance_to_ready_for_grading(repository, submission["id"])

    reopened = BatchRepository(database_path)
    reopened.initialize()
    stored = reopened.get_submission(submission["id"])
    assert stored["status"] == "ready_for_grading"
    with pytest.raises(InvalidStateTransitionError):
        reopened.transition_submission(submission["id"], "converting")


def test_failed_submission_requires_machine_and_safe_user_errors(
    tmp_path: Path,
) -> None:
    repository, batch_id, _, _ = create_batch_repository(tmp_path)
    submission = register_two_students(tmp_path, repository, batch_id)[0]

    with pytest.raises(ValueError):
        repository.transition_submission(submission["id"], "failed")

    failed = repository.transition_submission(
        submission["id"],
        "failed",
        error_code="pdf_conversion_failed",
        error_message="The student PDF could not be converted.",
    )

    assert failed["status"] == "failed"
    assert failed["error_code"] == "pdf_conversion_failed"
    assert failed["error_message"] == "The student PDF could not be converted."


def test_preprocessing_queue_dispatches_exactly_one_stable_id_job_per_student(
    tmp_path: Path,
) -> None:
    repository, batch_id, _, _ = create_batch_repository(tmp_path)
    submissions = register_two_students(tmp_path, repository, batch_id)
    queue = FakeQueue()

    transport_ids = BatchQueueOrchestrator(
        repository=repository,
        queue=queue,
    ).enqueue_preprocessing(batch_id)

    assert transport_ids == ["fake-queue-job-1", "fake-queue-job-2"]
    assert len(queue.calls) == len(submissions)
    assert {call["kwargs"]["submission_id"] for call in queue.calls} == {
        item["id"] for item in submissions
    }
    for call in queue.calls:
        assert set(call["kwargs"]) == {"submission_id"}
        assert isinstance(call["task_name"], str) and call["task_name"]
        # PDFs, names, and filesystem paths must be loaded by the worker from
        # SQLite, never copied into the Redis payload.
        assert "pdf" not in repr(call["kwargs"]).lower()
        assert "student_name" not in call["kwargs"]
        assert "source_pdf_path" not in call["kwargs"]


def test_grading_queue_creates_persisted_jobs_and_dispatches_only_job_ids(
    tmp_path: Path,
) -> None:
    repository, batch_id, scheme_id, _ = create_batch_repository(tmp_path)
    submissions = register_two_students(tmp_path, repository, batch_id)
    for submission in submissions:
        _advance_to_ready_for_grading(repository, submission["id"])
    queue = FakeQueue()

    transport_ids = BatchQueueOrchestrator(
        repository=repository,
        queue=queue,
    ).enqueue_grading(
        batch_id=batch_id,
        marking_scheme_id=scheme_id,
        prompt_version="grading-v1",
        model_id="gpt-5.6-terra",
    )

    assert transport_ids == ["fake-queue-job-1", "fake-queue-job-2"]
    jobs = repository.list_grading_jobs(batch_id)
    assert len(jobs) == 2
    assert {job["submission_id"] for job in jobs} == {
        item["id"] for item in submissions
    }
    assert {job["status"] for job in jobs} == {"queued"}
    assert {job["transport_job_id"] for job in jobs} == set(transport_ids)
    assert {job["prompt_version"] for job in jobs} == {"grading-v1"}
    assert {job["model_id"] for job in jobs} == {
        "gpt-5.6-terra"
    }
    for call in queue.calls:
        assert set(call["kwargs"]) == {"grading_job_id"}
        assert call["kwargs"]["grading_job_id"] in {job["id"] for job in jobs}


def test_one_queue_failure_is_recorded_without_blocking_other_students(
    tmp_path: Path,
) -> None:
    repository, batch_id, scheme_id, _ = create_batch_repository(
        tmp_path,
        batch_size=3,
    )
    uploads: list[StudentPdfUpload] = []
    for index in range(3):
        source = write_pdf(
            tmp_path / "uploads" / f"Student {index + 1} REG-{index + 1}.pdf"
        )
        uploads.append(StudentPdfUpload(source.name, source))
    submissions = BatchService(repository).register_student_pdfs(batch_id, uploads)
    for submission in submissions:
        _advance_to_ready_for_grading(repository, submission["id"])
    queue = FakeQueue(fail_on_calls={2})

    transport_ids = BatchQueueOrchestrator(
        repository=repository,
        queue=queue,
    ).enqueue_grading(
        batch_id=batch_id,
        marking_scheme_id=scheme_id,
        prompt_version="grading-v1",
        model_id="gpt-5.6-terra",
    )

    assert transport_ids == ["fake-queue-job-1", "fake-queue-job-3"]
    assert len(queue.calls) == 3
    jobs = repository.list_grading_jobs(batch_id)
    assert [job["status"] for job in jobs].count("queued") == 2
    failed = next(job for job in jobs if job["status"] == "failed")
    assert failed["error_code"] == "queue_enqueue_failed"
    assert "internal-token-must-not-leak" not in failed["error_message"]


def test_grading_job_and_result_survive_sqlite_reopen(tmp_path: Path) -> None:
    repository, batch_id, scheme_id, database_path = create_batch_repository(
        tmp_path
    )
    submission = register_two_students(tmp_path, repository, batch_id)[0]
    _advance_to_ready_for_grading(repository, submission["id"])
    job_id = repository.create_grading_job(
        submission_id=submission["id"],
        marking_scheme_id=scheme_id,
        prompt_version="grading-v1",
        model_id="gpt-5.6-terra",
    )

    repository.transition_grading_job(job_id, "grading")
    repository.transition_grading_job(job_id, "validating_result")
    payload = grading_result_fixture(student_id=submission["student_id"])
    result_id = repository.save_grading_result(job_id, payload)

    reopened = BatchRepository(database_path)
    reopened.initialize()
    assert reopened.get_grading_job(job_id)["status"] == "draft_ready"
    stored = reopened.get_grading_result(result_id)
    assert stored["grading_job_id"] == job_id
    assert stored["result"] == payload
