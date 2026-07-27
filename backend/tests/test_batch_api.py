from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend import main
from backend.batch_service import BatchService
from backend.tests.module_two_fixtures import (
    create_batch_repository,
    write_pdf,
)


class FakePreprocessingOrchestrator:
    def __init__(self) -> None:
        self.batch_ids: list[str] = []

    def enqueue_preprocessing(self, batch_id: str) -> list[str]:
        self.batch_ids.append(batch_id)
        return ["preprocess-1", "preprocess-2"]


class FakeDependencyQueue:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def enqueue_after(
        self,
        task_name: str,
        *,
        dependency_ids: list[str],
        **kwargs: Any,
    ) -> str:
        self.calls.append(
            {
                "task_name": task_name,
                "dependency_ids": list(dependency_ids),
                "kwargs": dict(kwargs),
            }
        )
        return "grading-dispatch-1"


class FakeGradingOrchestrator:
    def __init__(self) -> None:
        self.queue = FakeDependencyQueue()


class FakeRuntimeWorkerSupervisor:
    def start(self) -> dict[str, Any]:
        return self.status()

    def stop(self) -> None:
        return None

    def ensure_running(self) -> dict[str, Any]:
        return self.status()

    @staticmethod
    def status() -> dict[str, Any]:
        return {
            "enabled": True,
            "ready": True,
            "running_worker_count": 2,
            "worker_count": 2,
            "workers": [],
            "error_message": None,
        }


def test_batch_api_stores_profiles_and_chains_grading_offline(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repository, _, scheme_id, _ = create_batch_repository(
        tmp_path,
        batch_size=2,
    )
    # The fixture helper creates a batch for repository tests; this API test
    # needs only its ready scheme, so a separate API-created batch is expected.
    preprocessing = FakePreprocessingOrchestrator()
    grading = FakeGradingOrchestrator()
    monkeypatch.setattr(main, "get_repository", lambda: object())
    monkeypatch.setattr(main, "get_batch_repository", lambda: repository)
    monkeypatch.setattr(
        main,
        "get_batch_service",
        lambda: BatchService(
            repository,
            artifact_root=tmp_path / "api-artifacts",
        ),
    )
    monkeypatch.setattr(
        main,
        "get_preprocessing_orchestrator",
        lambda: preprocessing,
    )
    monkeypatch.setattr(
        main,
        "get_grading_orchestrator",
        lambda: grading,
    )
    monkeypatch.setattr(
        main,
        "get_runtime_worker_supervisor",
        lambda: FakeRuntimeWorkerSupervisor(),
    )

    first = write_pdf(tmp_path / "api" / "Aisha Student 10001.pdf")
    second = write_pdf(tmp_path / "api" / "Bilal Student 10002.pdf")
    with TestClient(main.app) as client:
        response = client.post(
            "/api/batches",
            data={
                "exam_board": "Pearson Edexcel",
                "grade_level": "IGCSE Year 11",
                "batch_size": "2",
                "teacher_name": "Ms Example Teacher",
                "class_section": "11-A",
                "marking_scheme_id": scheme_id,
            },
            files=[
                ("files", (first.name, first.read_bytes(), "application/pdf")),
                ("files", (second.name, second.read_bytes(), "application/pdf")),
            ],
        )

    assert response.status_code == 202
    payload = response.json()
    assert payload["status"] == "queued"
    assert payload["cost_summary"]["calculation_status"] == (
        "awaiting_submission"
    )
    assert payload["cost_summary"]["total_pkr"] == 0
    assert payload["cost_summary"]["total_tokens"] == 0
    assert payload["grading_policy"] == {
        "policy_version": "terra-sol-v1",
            "prompt_version": "grading-v3",
        "primary_model": "gpt-5.6-terra",
        "primary_reasoning_effort": "medium",
        "review_model": "gpt-5.6-sol",
        "review_reasoning_effort": "high",
        "image_detail": "high",
        "medium_confidence_count": 5,
        "maximum_quality_escalations": 1,
    }
    assert repository.get_batch(payload["id"])["grading_policy"] == (
        payload["grading_policy"]
    )
    assert {
        (student["student_name"], student["registration_number"])
        for student in payload["students"]
    } == {
        ("Aisha Student", "10001"),
        ("Bilal Student", "10002"),
    }
    assert all("source_pdf_path" not in student for student in payload["students"])
    assert preprocessing.batch_ids == [payload["id"]]
    assert grading.queue.calls == [
        {
            "task_name": "backend.workers.enqueue_grading_batch_job",
            "dependency_ids": ["preprocess-1", "preprocess-2"],
            "kwargs": {"batch_id": payload["id"]},
        }
    ]


def test_public_marking_scheme_omits_internal_storage_path() -> None:
    response = main._public_marking_scheme(
        {
            "id": "scheme-1",
            "paper_number": "PAPER-001",
            "source_pdf_path": r"C:\private\marking-scheme.pdf",
            "structured_scheme": {"questions": []},
        }
    )

    assert "source_pdf_path" not in response
    assert response["paper_number"] == "PAPER-001"


def test_public_marking_scheme_prefers_extracted_canonical_paper_number() -> None:
    response = main._public_marking_scheme(
        {
            "id": "scheme-1",
            "paper_number": "upload-alias",
            "structured_scheme": {
                "paper_number": "4PH1/2PR",
                "questions": [],
            },
        }
    )

    assert response["paper_number"] == "4PH1/2PR"
    assert response["upload_reference"] == "upload-alias"
