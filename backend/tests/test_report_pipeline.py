from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfReader

from backend import main
from backend.batch_service import BatchService, StudentPdfUpload
from backend.report_service import (
    generate_report_for_result,
    safe_report_filename,
)
from backend.tests.module_two_fixtures import (
    create_batch_repository,
    grading_result_fixture,
    write_pdf,
)


class _OfflineRuntimeWorkers:
    def start(self) -> dict:
        return self.status()

    def stop(self) -> None:
        return None

    def ensure_running(self) -> dict:
        return self.status()

    @staticmethod
    def status() -> dict:
        return {
            "enabled": False,
            "ready": True,
            "running_worker_count": 0,
            "worker_count": 2,
            "workers": [],
            "error_message": None,
        }


def _disable_runtime_workers(monkeypatch) -> None:
    monkeypatch.setattr(
        main,
        "get_runtime_worker_supervisor",
        lambda: _OfflineRuntimeWorkers(),
    )


def _selected_result(
    tmp_path: Path,
    *,
    requires_review: bool = False,
):
    repository, batch_id, scheme_id, database_path = create_batch_repository(
        tmp_path,
        batch_size=1,
    )
    source = write_pdf(
        tmp_path / "uploads" / "Sana Student 10001.pdf",
        "Synthetic student answer",
    )
    submission = BatchService(repository).register_student_pdfs(
        batch_id,
        [
            StudentPdfUpload(
                source_filename=source.name,
                source_pdf_path=source,
            )
        ],
    )[0]
    submission_id = str(submission["id"])
    for state in (
        "validating",
        "converting",
        "ready_for_grading",
        "grading",
        "validating_result",
    ):
        repository.transition_submission(submission_id, state)
    job_id = repository.create_grading_job(
        submission_id=submission_id,
        marking_scheme_id=scheme_id,
        prompt_version="grading-v2",
        model_id="gpt-5.6-terra",
    )
    repository.transition_grading_job(job_id, "grading")
    repository.transition_grading_job(job_id, "validating_result")
    result = grading_result_fixture(student_id=str(submission["student_id"]))
    result["provenance"] = {
        "model": "gpt-5.6-terra",
        "prompt_version": "grading-v2",
        "marking_scheme_version": f"{scheme_id}:v1",
    }
    candidate_id = repository.save_grading_candidate(
        job_id,
        result,
        decision={"required": requires_review, "reasons": []},
    )
    result_id = repository.finalize_grading_candidate(
        job_id,
        candidate_id,
        requires_review=requires_review,
    )
    return (
        repository,
        batch_id,
        submission_id,
        result_id,
        database_path,
    )


def test_report_handoff_is_verified_and_idempotent(tmp_path: Path) -> None:
    repository, _, submission_id, result_id, _ = _selected_result(tmp_path)
    artifact_root = tmp_path / "runtime"

    first = generate_report_for_result(
        result_id,
        repository=repository,
        artifact_root=artifact_root,
    )
    second = generate_report_for_result(
        result_id,
        repository=repository,
        artifact_root=artifact_root,
    )

    assert first == second
    assert first["status"] == "ready"
    record = repository.get_report_artifact(first["id"])
    path = Path(record["pdf_path"]).resolve()
    path.relative_to((artifact_root / "reports").resolve())
    assert path.read_bytes().startswith(b"%PDF-")
    assert len(PdfReader(path).pages) == record["page_count"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    assert repository.get_submission(submission_id)["status"] == "completed"


def test_tampered_report_is_regenerated_without_another_grading_result(
    tmp_path: Path,
) -> None:
    repository, _, submission_id, result_id, _ = _selected_result(tmp_path)
    artifact_root = tmp_path / "runtime"
    generated = generate_report_for_result(
        result_id,
        repository=repository,
        artifact_root=artifact_root,
    )
    record = repository.get_report_artifact(generated["id"])
    Path(record["pdf_path"]).write_bytes(b"tampered")

    repaired = generate_report_for_result(
        result_id,
        repository=repository,
        artifact_root=artifact_root,
    )

    assert repaired["id"] == generated["id"]
    repaired_record = repository.get_report_artifact(repaired["id"])
    assert Path(repaired_record["pdf_path"]).read_bytes().startswith(b"%PDF-")
    assert repository.get_grading_result(result_id)["id"] == result_id
    assert repository.get_submission(submission_id)["status"] == "completed"


def test_review_report_is_rendered_but_held_for_approval(tmp_path: Path) -> None:
    repository, _, submission_id, result_id, _ = _selected_result(
        tmp_path,
        requires_review=True,
    )

    generated = generate_report_for_result(
        result_id,
        repository=repository,
        artifact_root=tmp_path / "runtime",
    )

    assert generated["status"] == "ready"
    assert repository.get_submission(submission_id)["status"] == "needs_review"
    assert repository.get_report_artifact(generated["id"])[
        "requires_review"
    ]


def test_download_api_never_exposes_json_or_internal_path(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _disable_runtime_workers(monkeypatch)
    repository, batch_id, _, result_id, _ = _selected_result(tmp_path)
    artifact_root = tmp_path / "runtime"
    generated = generate_report_for_result(
        result_id,
        repository=repository,
        artifact_root=artifact_root,
    )
    monkeypatch.setattr(main, "get_repository", lambda: object())
    monkeypatch.setattr(main, "get_batch_repository", lambda: repository)
    monkeypatch.setattr(
        main,
        "settings",
        replace(main.settings, artifact_root=artifact_root),
    )

    with TestClient(main.app) as client:
        batch_response = client.get(f"/api/batches/{batch_id}")
        download = client.get(
            f"/api/reports/{generated['id']}/download"
        )

    assert batch_response.status_code == 200
    student = batch_response.json()["students"][0]
    assert "report_json" not in student
    assert "pdf_path" not in student
    assert "sha256" not in student
    assert student["report_download_url"].endswith("/download")
    assert download.status_code == 200
    assert download.content.startswith(b"%PDF-")
    assert download.headers["cache-control"] == "private, no-store, max-age=0"
    assert download.headers["x-content-type-options"] == "nosniff"
    assert "attachment" in download.headers["content-disposition"]


def test_download_rejects_report_path_outside_controlled_storage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _disable_runtime_workers(monkeypatch)
    repository, _, submission_id, result_id, database_path = _selected_result(
        tmp_path
    )
    artifact_root = tmp_path / "runtime"
    generated = generate_report_for_result(
        result_id,
        repository=repository,
        artifact_root=artifact_root,
    )
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"%PDF-1.4\noutside")
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            UPDATE report_artifacts
            SET pdf_path = ?, file_size_bytes = ?, sha256 = ?
            WHERE id = ?
            """,
            (
                str(outside),
                outside.stat().st_size,
                hashlib.sha256(outside.read_bytes()).hexdigest(),
                generated["id"],
            ),
        )
    monkeypatch.setattr(main, "get_repository", lambda: object())
    monkeypatch.setattr(main, "get_batch_repository", lambda: repository)
    monkeypatch.setattr(
        main,
        "settings",
        replace(main.settings, artifact_root=artifact_root),
    )

    with TestClient(main.app) as client:
        response = client.get(
            f"/api/reports/{generated['id']}/download"
        )

    assert response.status_code == 409
    assert outside.read_bytes() == b"%PDF-1.4\noutside"
    assert repository.get_report_artifact(generated["id"])["status"] == "failed"
    assert repository.get_submission(submission_id)["status"] == "report_failed"


def test_review_report_download_is_forbidden(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _disable_runtime_workers(monkeypatch)
    repository, _, _, result_id, _ = _selected_result(
        tmp_path,
        requires_review=True,
    )
    artifact_root = tmp_path / "runtime"
    generated = generate_report_for_result(
        result_id,
        repository=repository,
        artifact_root=artifact_root,
    )
    monkeypatch.setattr(main, "get_repository", lambda: object())
    monkeypatch.setattr(main, "get_batch_repository", lambda: repository)
    monkeypatch.setattr(
        main,
        "settings",
        replace(main.settings, artifact_root=artifact_root),
    )

    with TestClient(main.app) as client:
        response = client.get(
            f"/api/reports/{generated['id']}/download"
        )

    assert response.status_code == 403


def test_report_filename_is_bounded_and_path_safe() -> None:
    filename = safe_report_filename(
        "../../Sana / Student",
        "2023:425",
        "PAPER\\001",
    )

    assert filename.endswith(".pdf")
    assert "/" not in filename
    assert "\\" not in filename
    assert ".." not in filename
    assert len(filename) <= 124
