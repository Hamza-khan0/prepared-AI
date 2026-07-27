from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, BinaryIO

import pytest
from PIL import Image

from backend.batch_service import BatchService, StudentPdfUpload
from backend.openai_batch import (
    BatchImageInput,
    BatchRequestValidationError,
    OpenAIBatchClient,
    build_responses_request,
    extract_response_json,
    parse_batch_output_line,
    poll_and_import_batch,
    prepare_grading_request,
    submit_prepared_batch,
)
from backend.tests.module_two_fixtures import (
    grading_result_fixture,
    create_batch_repository,
    write_pdf,
)


class FakeFilesResource:
    def __init__(self) -> None:
        self.uploaded: bytes | None = None
        self.downloads: dict[str, bytes] = {}

    def create(self, *, file: BinaryIO, purpose: str) -> dict[str, str]:
        assert purpose == "batch"
        self.uploaded = file.read()
        return {"id": "file-input-1"}

    def content(self, file_id: str) -> bytes:
        return self.downloads[file_id]


class FakeBatchesResource:
    def __init__(self) -> None:
        self.created_with: dict[str, Any] | None = None
        self.retrieve_result: dict[str, Any] = {
            "id": "batch-provider-1",
            "status": "completed",
            "input_file_id": "file-input-1",
            "output_file_id": "file-output-1",
            "usage": {
                "input_tokens": 1_200,
                "input_tokens_details": {"cached_tokens": 200},
                "output_tokens": 300,
                "total_tokens": 1_500,
            },
        }

    def create(self, **kwargs: Any) -> dict[str, Any]:
        self.created_with = kwargs
        return {
            "id": "batch-provider-1",
            "status": "validating",
            "input_file_id": kwargs["input_file_id"],
        }

    def retrieve(self, batch_id: str) -> dict[str, Any]:
        assert batch_id == "batch-provider-1"
        return dict(self.retrieve_result)

    def cancel(self, batch_id: str) -> dict[str, Any]:
        return {"id": batch_id, "status": "cancelled"}


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.files = FakeFilesResource()
        self.batches = FakeBatchesResource()


def test_responses_request_uses_strict_schema_and_traceable_image() -> None:
    request = build_responses_request(
        custom_id="grading-job-1",
        model="gpt-5.6-terra",
        system_prompt="Fixed grading instructions.",
        context_json='{"board":"Pearson Edexcel","grade_level":"Year 11"}',
        marking_scheme={"paper_number": "PAPER-001", "questions": []},
        student_profile={"student_id": "student-1"},
        images=[
            BatchImageInput(
                artifact_id="artifact-1",
                image_url="data:image/png;base64,AAAA",
                page_number=1,
                artifact_type="page",
                ordinal=0,
                mapping_status="unmapped",
                review_required=True,
            )
        ],
    )

    assert request["method"] == "POST"
    assert request["url"] == "/v1/responses"
    assert request["body"]["model"] == "gpt-5.6-terra"
    assert request["body"]["text"]["format"]["type"] == "json_schema"
    assert request["body"]["text"]["format"]["strict"] is True
    image_items = [
        item
        for message in request["body"]["input"]
        for item in message["content"]
        if item["type"] == "input_image"
    ]
    assert image_items == [
        {
            "type": "input_image",
            "image_url": "data:image/png;base64,AAAA",
            "detail": "high",
        }
    ]


def test_new_grading_requests_reject_cropped_artifact_types() -> None:
    with pytest.raises(BatchRequestValidationError, match="must be page"):
        BatchImageInput(
            artifact_id="legacy-crop-1",
            image_url="data:image/png;base64,AAAA",
            page_number=1,
            artifact_type="text",
            ordinal=1,
        )


def test_openai_batch_adapter_is_fully_dependency_injected(tmp_path: Path) -> None:
    input_path = tmp_path / "input.jsonl"
    input_path.write_text('{"custom_id":"request-1"}\n', encoding="utf-8")
    fake = FakeOpenAIClient()
    fake.files.downloads["file-output-1"] = b'{"result":"offline"}\n'
    adapter = OpenAIBatchClient(fake)

    file_id = adapter.upload_jsonl(input_path)
    provider = adapter.create_batch(file_id)
    completed = adapter.retrieve_batch(provider.id)

    assert file_id == "file-input-1"
    assert fake.files.uploaded == input_path.read_bytes()
    assert fake.batches.created_with is not None
    assert fake.batches.created_with["endpoint"] == "/v1/responses"
    assert fake.batches.created_with["completion_window"] == "24h"
    assert fake.batches.created_with["output_expires_after"] == {
        "anchor": "created_at",
        "seconds": 86_400,
    }
    assert completed.is_successful
    assert completed.usage == fake.batches.retrieve_result["usage"]
    assert adapter.download_file("file-output-1") == b'{"result":"offline"}\n'

    with pytest.raises(BatchRequestValidationError, match="upload limit"):
        OpenAIBatchClient(
            fake,
            maximum_upload_bytes=5,
        ).upload_jsonl(input_path)


def test_batch_output_parser_extracts_responses_json() -> None:
    expected = {"schema_version": "1.0"}
    record = parse_batch_output_line(
        {
            "custom_id": "grading-job-1",
            "response": {
                "status_code": 200,
                "request_id": "request-1",
                "body": {
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": json.dumps(expected),
                                }
                            ],
                        }
                    ]
                },
            },
            "error": None,
        }
    )

    assert record.succeeded
    assert extract_response_json(record) == expected


def test_high_level_batch_pipeline_imports_validated_result_offline(
    tmp_path: Path,
) -> None:
    repository, batch_id, scheme_id, database_path = create_batch_repository(
        tmp_path,
        batch_size=1,
    )
    # Simulate a scheme and legacy batch stored under a user-entered alias.
    # The extracted structured JSON remains the canonical grading identity.
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            UPDATE papers SET paper_number = 'upload-alias'
            WHERE id = (SELECT paper_id FROM marking_schemes WHERE id = ?)
            """,
            (scheme_id,),
        )
        connection.execute(
            "UPDATE batches SET paper_number = 'upload-alias' WHERE id = ?",
            (batch_id,),
        )
    source_pdf = write_pdf(
        tmp_path / "uploads" / "Student Example 900001.pdf",
        "Synthetic answer",
    )
    submission = BatchService(repository).register_student_pdfs(
        batch_id,
        [
            StudentPdfUpload(
                source_filename=source_pdf.name,
                source_pdf_path=source_pdf,
            )
        ],
    )[0]
    submission_id = str(submission["id"])
    for status in ("validating", "converting", "cropping", "ready_for_grading"):
        repository.transition_submission(submission_id, status)

    page_path = tmp_path / "artifacts" / "page-0001.png"
    page_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), "white").save(page_path)
    repository.replace_submission_artifacts(
        submission_id,
        [
            {
                "id": "artifact-answer-1",
                "artifact_type": "page",
                "page_number": 1,
                "ordinal": 0,
                "file_path": str(page_path),
                "bbox": None,
                "confidence": None,
                "metadata": {
                    "source": "complete_rendered_page",
                },
            }
        ],
    )
    grading_job_id = repository.create_grading_job(
        submission_id=submission_id,
        marking_scheme_id=scheme_id,
        prompt_version="grading-v1",
        model_id="gpt-5.6-terra",
    )
    repository.set_grading_job_transport_id(grading_job_id, "transport-job-1")

    prepared = prepare_grading_request(
        grading_job_id=grading_job_id,
        repository=repository,
        artifact_root=tmp_path / "runtime",
    )
    assert prepared["status"] == "prepared"

    fake = FakeOpenAIClient()
    adapter = OpenAIBatchClient(fake)
    submitted = submit_prepared_batch(
        batch_id=batch_id,
        repository=repository,
        client=adapter,
        artifact_root=tmp_path / "runtime",
    )
    assert submitted["status"] == "validating"
    assert fake.files.uploaded is not None
    assert b'"url":"/v1/responses"' in fake.files.uploaded
    assert str(page_path).encode("utf-8") not in fake.files.uploaded
    assert b"Ms Example Teacher" not in fake.files.uploaded
    assert b"Student Example" not in fake.files.uploaded
    assert b"900001" not in fake.files.uploaded
    assert fake.batches.created_with is not None
    assert fake.batches.created_with["extra_headers"] == {
        "Idempotency-Key": submitted["provider_batch_record_id"],
    }
    assert repository.get_submission(submission_id)["status"] == "grading"
    assert repository.get_batch(batch_id)["status"] == "grading"

    result = grading_result_fixture(
        student_id=str(submission["student_id"]),
    )
    result["provenance"] = {
        "model": "gpt-5.6-terra",
        "prompt_version": "grading-v1",
        "marking_scheme_version": f"{scheme_id}:v1",
    }
    provider_line = {
        "custom_id": repository.get_grading_job(grading_job_id)["custom_id"],
        "response": {
            "status_code": 200,
            "request_id": "request-provider-1",
                "body": {
                    "usage": {
                        "input_tokens": 1_200,
                        "input_tokens_details": {"cached_tokens": 200},
                        "output_tokens": 300,
                        "total_tokens": 1_500,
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
                ]
            },
        },
        "error": None,
    }
    fake.files.downloads["file-output-1"] = (
        json.dumps(provider_line) + "\n"
    ).encode("utf-8")

    imported = poll_and_import_batch(
        provider_batch_id=submitted["provider_batch_record_id"],
        repository=repository,
        client=adapter,
        artifact_root=tmp_path / "runtime",
    )

    assert imported["imported"] == 1
    assert imported["failed"] == 0
    stored = repository.get_grading_result_for_submission(submission_id)
    assert stored is not None
    assert stored["result"] == result
    attempts = repository.list_grading_attempts(grading_job_id)
    assert len(attempts) == 1
    assert attempts[0]["validation_status"] == "passed"
    assert attempts[0]["provider_batch_id"] == "batch-provider-1"
    assert attempts[0]["provider_request_id"] == "request-provider-1"
    assert attempts[0]["prompt_hash"]
    provider_run = repository.list_provider_batches(batch_id)[0]
    assert provider_run["usage"]["total_tokens"] == 1_500
    assert repository.get_submission(submission_id)["status"] == "completed"
    report = repository.get_report_for_submission(submission_id)
    assert report is not None
    assert report["status"] == "ready"
    assert imported["reports_ready"] == 1
    assert imported["reports_failed"] == 0
    assert repository.get_batch(batch_id)["status"] == "completed"


def test_terminal_provider_batch_allows_an_isolated_retry_run(
    tmp_path: Path,
) -> None:
    repository, batch_id, _, _ = create_batch_repository(tmp_path, batch_size=1)

    first = repository.claim_provider_batch(
        batch_id,
        str(tmp_path / "run-1" / "input.jsonl"),
        "grading-v1",
        "gpt-5.6-terra",
    )
    assert first is not None
    repository.update_provider_batch(
        first,
        provider_batch_id="batch-provider-first",
        status="completed",
    )

    second = repository.claim_provider_batch(
        batch_id,
        str(tmp_path / "run-2" / "input.jsonl"),
        "grading-v1",
        "gpt-5.6-terra",
    )

    assert second is not None and second != first
    runs = repository.list_provider_batches(batch_id)
    assert [run["run_number"] for run in runs] == [1, 2]


def test_provider_batch_usage_round_trips_through_sqlite(tmp_path: Path) -> None:
    repository, batch_id, _, _ = create_batch_repository(
        tmp_path,
        batch_size=1,
    )
    record_id = repository.claim_provider_batch(
        batch_id,
        str(tmp_path / "run" / "input.jsonl"),
        "grading-v1",
        "gpt-5.6-terra",
    )
    assert record_id is not None
    usage = {
        "input_tokens": 1_200,
        "input_tokens_details": {"cached_tokens": 200},
        "output_tokens": 300,
        "total_tokens": 1_500,
    }

    repository.update_provider_batch(
        record_id,
        status="completed",
        usage_json=usage,
    )

    assert repository.get_provider_batch(record_id)["usage"] == usage
    assert repository.list_provider_batches(batch_id)[0]["usage"] == usage
