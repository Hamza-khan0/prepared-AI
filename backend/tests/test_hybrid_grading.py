from __future__ import annotations

import json
from pathlib import Path
from typing import Any, BinaryIO

import pytest
from PIL import Image

from backend.batch_repository import InvalidStateTransitionError
from backend.batch_service import BatchService, StudentPdfUpload
from backend.openai_batch import (
    BatchImageInput,
    OpenAIBatchClient,
    build_responses_request,
    poll_and_import_batch,
    prepare_grading_request,
    submit_prepared_batch,
)
from backend.tests.module_two_fixtures import (
    create_batch_repository,
    grading_result_fixture,
    write_pdf,
)


class Files:
    def __init__(self) -> None:
        self.downloads: dict[str, bytes] = {}

    def create(self, *, file: BinaryIO, purpose: str) -> dict[str, str]:
        assert purpose == "batch"
        file.read()
        return {"id": "input-file"}

    def content(self, file_id: str) -> bytes:
        return self.downloads[file_id]


class Batches:
    def __init__(self, provider_id: str, output_id: str) -> None:
        self.provider_id = provider_id
        self.output_id = output_id

    def create(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "id": self.provider_id,
            "status": "validating",
            "input_file_id": kwargs["input_file_id"],
        }

    def retrieve(self, batch_id: str) -> dict[str, Any]:
        assert batch_id == self.provider_id
        return {
            "id": self.provider_id,
            "status": "completed",
            "input_file_id": "input-file",
            "output_file_id": self.output_id,
        }

    def cancel(self, batch_id: str) -> dict[str, Any]:
        return {"id": batch_id, "status": "cancelled"}


class Provider:
    def __init__(self, provider_id: str, output_id: str) -> None:
        self.files = Files()
        self.batches = Batches(provider_id, output_id)


def _provider_line(
    *,
    custom_id: str,
    result: dict[str, Any],
) -> bytes:
    return (
        json.dumps(
            {
                "custom_id": custom_id,
                "response": {
                    "status_code": 200,
                    "request_id": f"request-{custom_id}",
                    "body": {
                        "usage": {
                            "input_tokens": 100,
                            "output_tokens": 50,
                        },
                        "output": [
                            {
                                "type": "message",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": json.dumps(result),
                                    }
                                ],
                            }
                        ],
                    },
                },
                "error": None,
            }
        )
        + "\n"
    ).encode("utf-8")


def _ready_submission(tmp_path: Path) -> tuple[Any, str, str, str]:
    repository, batch_id, scheme_id, _ = create_batch_repository(
        tmp_path,
        batch_size=1,
    )
    source = write_pdf(
        tmp_path / "uploads" / "Student Example 900001.pdf",
        "Synthetic answer",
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
    for status in ("validating", "converting", "ready_for_grading"):
        repository.transition_submission(submission_id, status)
    page_path = tmp_path / "artifacts" / "page-0001.png"
    page_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (30, 30), "white").save(page_path)
    repository.replace_submission_artifacts(
        submission_id,
        [
            {
                "id": "complete-page-1",
                "artifact_type": "page",
                "page_number": 1,
                "ordinal": 1,
                "file_path": str(page_path),
                "bbox": None,
                "confidence": None,
                "metadata": {
                    "source": "complete_rendered_page",
                },
            }
        ],
    )
    return repository, batch_id, scheme_id, submission_id


def test_terra_and_sol_requests_use_explicit_reasoning_without_temperature() -> None:
    common = {
        "custom_id": "grading-job-1",
        "system_prompt": "Fixed grading instructions.",
        "context_json": '{"board":"Pearson","grade_level":"Year 11"}',
        "marking_scheme": {"paper_number": "PAPER-001", "questions": []},
        "student_profile": {"student_id": "student-1"},
        "images": [
            BatchImageInput(
                artifact_id="artifact-1",
                image_url="data:image/png;base64,AAAA",
                page_number=1,
                artifact_type="page",
                ordinal=0,
            )
        ],
    }
    terra = build_responses_request(
        **common,
        model="gpt-5.6-terra",
        reasoning_effort="medium",
    )
    sol = build_responses_request(
        **common,
        model="gpt-5.6-sol",
        reasoning_effort="high",
    )

    assert terra["body"]["reasoning"] == {"effort": "medium"}
    assert sol["body"]["reasoning"] == {"effort": "high"}
    assert "temperature" not in terra["body"]
    manifest_text = terra["body"]["input"][1]["content"][0]["text"]
    assert '"artifact_type":"page"' in manifest_text
    assert "Inspect every complete paper page" in manifest_text


def test_low_confidence_terra_candidate_routes_once_to_sol_and_sol_is_final(
    tmp_path: Path,
) -> None:
    repository, batch_id, scheme_id, submission_id = _ready_submission(
        tmp_path
    )
    submission = repository.get_submission(submission_id)
    primary_id = repository.create_grading_job(
        submission_id=submission_id,
        marking_scheme_id=scheme_id,
        prompt_version="grading-v2",
        model_id="gpt-5.6-terra",
        route="primary",
        reasoning_effort="medium",
        policy_version="terra-sol-v1",
    )
    repository.set_grading_job_transport_id(primary_id, "terra-transport")
    prepare_grading_request(
        grading_job_id=primary_id,
        repository=repository,
        artifact_root=tmp_path / "runtime",
        image_detail="high",
    )
    terra_provider = Provider("provider-terra", "output-terra")
    terra_adapter = OpenAIBatchClient(terra_provider)
    terra_run = submit_prepared_batch(
        batch_id=batch_id,
        model_id="gpt-5.6-terra",
        repository=repository,
        client=terra_adapter,
        artifact_root=tmp_path / "runtime",
    )
    terra_result = grading_result_fixture(
        student_id=str(submission["student_id"]),
    )
    terra_result["questions"][0]["criteria_results"][1]["confidence"] = "low"
    terra_result["provenance"] = {
        "model": "gpt-5.6-terra",
        "prompt_version": "grading-v2",
        "marking_scheme_version": f"{scheme_id}:v1",
    }
    terra_provider.files.downloads["output-terra"] = _provider_line(
        custom_id=repository.get_grading_job(primary_id)["custom_id"],
        result=terra_result,
    )

    terra_import = poll_and_import_batch(
        provider_batch_id=terra_run["provider_batch_record_id"],
        repository=repository,
        client=terra_adapter,
        artifact_root=tmp_path / "runtime",
        review_model_id="gpt-5.6-sol",
        review_reasoning_effort="high",
        policy_version="terra-sol-v1",
        medium_confidence_count=3,
    )

    assert terra_import["imported"] == 0
    assert terra_import["escalated"] == 1
    assert len(terra_import["review_job_ids"]) == 1
    review_id = terra_import["review_job_ids"][0]
    assert repository.get_grading_candidate_for_job(primary_id) is not None
    assert repository.get_grading_result_for_submission(submission_id) is None
    assert repository.get_grading_job(primary_id)["status"] == (
        "review_requested"
    )
    review_job = repository.get_grading_job(review_id)
    assert review_job["route"] == "review"
    assert review_job["parent_job_id"] == primary_id
    assert review_job["reasoning_effort"] == "high"

    # Re-importing the Terra output cannot create a second Sol child.
    duplicate = poll_and_import_batch(
        provider_batch_id=terra_run["provider_batch_record_id"],
        repository=repository,
        client=terra_adapter,
        artifact_root=tmp_path / "runtime",
        review_model_id="gpt-5.6-sol",
        review_reasoning_effort="high",
        policy_version="terra-sol-v1",
    )
    assert duplicate["review_job_ids"] == [review_id]
    assert len(
        [
            job
            for job in repository.list_grading_jobs(batch_id)
            if job["route"] == "review"
        ]
    ) == 1

    repository.set_grading_job_transport_id(review_id, "sol-transport")
    prepare_grading_request(
        grading_job_id=review_id,
        repository=repository,
        artifact_root=tmp_path / "runtime",
        image_detail="high",
    )
    sol_provider = Provider("provider-sol", "output-sol")
    sol_adapter = OpenAIBatchClient(sol_provider)
    sol_run = submit_prepared_batch(
        batch_id=batch_id,
        model_id="gpt-5.6-sol",
        repository=repository,
        client=sol_adapter,
        artifact_root=tmp_path / "runtime",
    )
    sol_result = grading_result_fixture(
        student_id=str(submission["student_id"]),
    )
    for question in sol_result["questions"]:
        for criterion in question["criteria_results"]:
            criterion["confidence"] = "high"
    sol_result["provenance"] = {
        "model": "gpt-5.6-sol",
        "prompt_version": "grading-v2",
        "marking_scheme_version": f"{scheme_id}:v1",
    }
    sol_provider.files.downloads["output-sol"] = _provider_line(
        custom_id=repository.get_grading_job(review_id)["custom_id"],
        result=sol_result,
    )

    sol_import = poll_and_import_batch(
        provider_batch_id=sol_run["provider_batch_record_id"],
        repository=repository,
        client=sol_adapter,
        artifact_root=tmp_path / "runtime",
        review_model_id="gpt-5.6-sol",
        review_reasoning_effort="high",
        policy_version="terra-sol-v1",
    )
    assert sol_import["imported"] == 1
    final = repository.get_grading_result_for_submission(submission_id)
    assert final is not None
    assert final["model_id"] == "gpt-5.6-sol"
    assert final["result"] == sol_result
    assert final["requires_review"] is False
    assert repository.get_submission(submission_id)["status"] == "completed"
    assert repository.get_report_for_submission(submission_id)["status"] == "ready"
    assert len(repository.list_provider_batches(batch_id)) == 2

    terra_candidate = repository.get_grading_candidate_for_job(primary_id)
    assert terra_candidate is not None
    with pytest.raises(
        InvalidStateTransitionError,
        match="immutable final",
    ):
        repository.finalize_grading_candidate(
            primary_id,
            terra_candidate["id"],
        )


def test_invalid_terra_routes_to_sol_and_invalid_sol_requires_human_review(
    tmp_path: Path,
) -> None:
    repository, batch_id, scheme_id, submission_id = _ready_submission(
        tmp_path
    )
    submission = repository.get_submission(submission_id)
    primary_id = repository.create_grading_job(
        submission_id=submission_id,
        marking_scheme_id=scheme_id,
        prompt_version="grading-v2",
        model_id="gpt-5.6-terra",
        route="primary",
        reasoning_effort="medium",
        policy_version="terra-sol-v1",
    )
    repository.set_grading_job_transport_id(primary_id, "terra-transport")
    prepare_grading_request(
        grading_job_id=primary_id,
        repository=repository,
        artifact_root=tmp_path / "runtime",
    )
    terra_provider = Provider("provider-terra-invalid", "output-terra-invalid")
    terra_adapter = OpenAIBatchClient(terra_provider)
    terra_run = submit_prepared_batch(
        batch_id=batch_id,
        model_id="gpt-5.6-terra",
        repository=repository,
        client=terra_adapter,
        artifact_root=tmp_path / "runtime",
    )
    invalid = grading_result_fixture(
        student_id=str(submission["student_id"]),
    )
    invalid["summary"]["awarded_marks"] = 999
    invalid["provenance"] = {
        "model": "gpt-5.6-terra",
        "prompt_version": "grading-v2",
        "marking_scheme_version": f"{scheme_id}:v1",
    }
    terra_provider.files.downloads["output-terra-invalid"] = _provider_line(
        custom_id=repository.get_grading_job(primary_id)["custom_id"],
        result=invalid,
    )
    terra_import = poll_and_import_batch(
        provider_batch_id=terra_run["provider_batch_record_id"],
        repository=repository,
        client=terra_adapter,
        artifact_root=tmp_path / "runtime",
        review_model_id="gpt-5.6-sol",
    )
    assert terra_import["escalated"] == 1
    assert repository.get_grading_candidate_for_job(primary_id) is None
    review_id = terra_import["review_job_ids"][0]

    repository.set_grading_job_transport_id(review_id, "sol-transport")
    prepare_grading_request(
        grading_job_id=review_id,
        repository=repository,
        artifact_root=tmp_path / "runtime",
    )
    sol_provider = Provider("provider-sol-invalid", "output-sol-invalid")
    sol_adapter = OpenAIBatchClient(sol_provider)
    sol_run = submit_prepared_batch(
        batch_id=batch_id,
        model_id="gpt-5.6-sol",
        repository=repository,
        client=sol_adapter,
        artifact_root=tmp_path / "runtime",
    )
    invalid["provenance"]["model"] = "gpt-5.6-sol"
    sol_provider.files.downloads["output-sol-invalid"] = _provider_line(
        custom_id=repository.get_grading_job(review_id)["custom_id"],
        result=invalid,
    )
    sol_import = poll_and_import_batch(
        provider_batch_id=sol_run["provider_batch_record_id"],
        repository=repository,
        client=sol_adapter,
        artifact_root=tmp_path / "runtime",
        review_model_id="gpt-5.6-sol",
    )

    assert sol_import["needs_review"] == 1
    assert repository.get_grading_result_for_submission(submission_id) is None
    assert repository.get_grading_job(review_id)["status"] == "needs_review"
    assert repository.get_submission(submission_id)["status"] == "needs_review"
    assert repository.get_batch(batch_id)["status"] == "partial"


def test_valid_review_with_remaining_risk_keeps_report_but_requires_approval(
    tmp_path: Path,
) -> None:
    repository, _, scheme_id, submission_id = _ready_submission(tmp_path)
    submission = repository.get_submission(submission_id)
    primary_id = repository.create_grading_job(
        submission_id=submission_id,
        marking_scheme_id=scheme_id,
        prompt_version="grading-v2",
        model_id="gpt-5.6-terra",
        route="primary",
        reasoning_effort="medium",
        policy_version="terra-sol-v1",
    )
    repository.transition_grading_job(primary_id, "grading")
    repository.transition_grading_job(primary_id, "validating_result")
    repository.transition_submission(submission_id, "grading")
    repository.transition_submission(submission_id, "validating_result")
    review_id = repository.request_grading_review(
        primary_id,
        model_id="gpt-5.6-sol",
        reasoning_effort="high",
        policy_version="terra-sol-v1",
        reasons=["preprocessing_review_required"],
    )
    repository.set_grading_job_transport_id(review_id, "sol-transport")
    repository.transition_grading_job(review_id, "preparing")
    repository.transition_grading_job(review_id, "prepared")
    repository.transition_grading_job(review_id, "grading")
    repository.transition_grading_job(review_id, "validating_result")
    result = grading_result_fixture(
        student_id=str(submission["student_id"]),
    )
    result["provenance"] = {
        "model": "gpt-5.6-sol",
        "prompt_version": "grading-v2",
        "marking_scheme_version": f"{scheme_id}:v1",
    }
    candidate_id = repository.save_grading_candidate(
        review_id,
        result,
        decision={
            "required": True,
            "reasons": ["preprocessing_review_required"],
            "policy_version": "terra-sol-v1",
        },
    )
    repository.finalize_grading_candidate(
        review_id,
        candidate_id,
        requires_review=True,
    )

    stored = repository.get_grading_result_for_submission(submission_id)
    assert stored is not None
    assert stored["requires_review"] is True
    assert repository.get_submission(submission_id)["status"] == "needs_review"
