"""RQ worker entry points for student preprocessing and batch grading.

Each public job accepts one stable SQLite identifier. Runtime dependencies
are constructed inside the job so importing this module never opens SQLite or
connects to Redis/OpenAI.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .models.pdf_to_image import (
    PdfConversionError,
    PdfPage,
    PdfToImageConverter,
)


class WorkerJobError(RuntimeError):
    """Safe worker failure suitable for RQ failure metadata."""


class RepositoryCapabilityError(WorkerJobError):
    """Raised when a required durable repository method is missing."""


class ProviderBatchPending(WorkerJobError):
    """Signal an asynchronous provider batch that RQ should poll again."""


class SubmissionRepository(Protocol):
    def get_submission(self, submission_id: str) -> Mapping[str, Any]: ...

    def transition_submission(
        self,
        submission_id: str,
        status: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class WorkerRuntime:
    repository: Any
    artifact_root: Path
    converter: PdfToImageConverter


@dataclass(frozen=True, slots=True)
class ProcessingOutcome:
    submission_id: str
    status: str
    page_count: int
    region_count: int
    unmapped_region_count: int

    def to_dict(self) -> dict[str, int | str]:
        return {
            "submission_id": self.submission_id,
            "status": self.status,
            "page_count": self.page_count,
            "region_count": self.region_count,
            "unmapped_region_count": self.unmapped_region_count,
        }


class SubmissionProcessor:
    """Convert one student PDF into complete page images and register them."""

    def __init__(
        self,
        repository: SubmissionRepository,
        *,
        artifact_root: Path,
        converter: PdfToImageConverter,
    ) -> None:
        self.repository = repository
        self.artifact_root = Path(artifact_root)
        self.converter = converter

    def process(self, submission_id: str) -> ProcessingOutcome:
        _validate_stable_id(submission_id, "submission_id")
        submission = dict(self.repository.get_submission(submission_id))
        status = str(submission.get("status", ""))

        if status == "ready_for_grading":
            artifacts = _list_submission_artifacts(
                self.repository,
                submission_id,
            )
            return ProcessingOutcome(
                submission_id=submission_id,
                status=status,
                page_count=sum(
                    item.get("artifact_type") == "page"
                    for item in artifacts
                ),
                region_count=0,
                unmapped_region_count=0,
            )
        if status == "failed":
            raise WorkerJobError(
                "This failed submission must be explicitly reset before retry."
            )
        if status not in {
            "uploaded",
            "validating",
            "converting",
            "cropping",
        }:
            raise WorkerJobError(
                "The submission is not in a processable state."
            )

        source_path = _submission_pdf_path(submission)
        staging_directory: Path | None = None
        published_directory: Path | None = None
        current_stage = status

        try:
            if current_stage == "uploaded":
                self.repository.transition_submission(
                    submission_id,
                    "validating",
                )
                current_stage = "validating"
            _validate_source_pdf(source_path)

            if current_stage == "validating":
                self.repository.transition_submission(
                    submission_id,
                    "converting",
                )
                current_stage = "converting"

            batch_token = _path_token(str(submission["batch_id"]))
            student_token = _path_token(str(submission["student_id"]))
            runs_root = (
                self.artifact_root
                / "student_runs"
                / batch_token
                / student_token
                / "runs"
            )
            runs_root.mkdir(parents=True, exist_ok=True)
            staging_directory = Path(
                tempfile.mkdtemp(prefix=".staging-", dir=runs_root)
            )
            pages_directory = staging_directory / "pages"

            pages = self.converter.convert(source_path, pages_directory)
            profile_path = self._write_profile_artifact(
                submission,
                staging_directory,
            )

            run_id = uuid.uuid4().hex
            published_directory = runs_root / run_id
            os.replace(staging_directory, published_directory)
            staging_directory = None

            artifact_records = _artifact_records(
                pages=pages,
                profile_path=profile_path,
                staging_root=Path(profile_path).parent,
                published_root=published_directory,
                processing_run_id=run_id,
            )
            _replace_submission_artifacts(
                self.repository,
                submission_id,
                artifact_records,
            )
            self.repository.transition_submission(
                submission_id,
                "ready_for_grading",
            )
            return ProcessingOutcome(
                submission_id=submission_id,
                status="ready_for_grading",
                page_count=len(pages),
                region_count=0,
                unmapped_region_count=0,
            )
        except Exception as exc:
            error_code, error_message = _safe_processing_error(exc)
            _mark_submission_failed(
                self.repository,
                submission_id,
                error_code,
                error_message,
            )
            raise WorkerJobError(error_message) from exc
        finally:
            if staging_directory is not None:
                _remove_owned_staging_directory(
                    staging_directory,
                    self.artifact_root,
                )

    def _write_profile_artifact(
        self,
        submission: Mapping[str, Any],
        staging_directory: Path,
    ) -> Path:
        profile = _submission_profile(self.repository, submission)
        profile_path = staging_directory / "profile.json"
        _write_json_atomic(profile_path, profile)
        return profile_path


def process_submission_job(submission_id: str) -> dict[str, int | str]:
    """RQ entry point for the complete-paper PDF-to-images pipeline."""

    runtime = _default_worker_runtime()
    processor = SubmissionProcessor(
        runtime.repository,
        artifact_root=runtime.artifact_root,
        converter=runtime.converter,
    )
    return processor.process(submission_id).to_dict()


def enqueue_grading_batch_job(batch_id: str) -> dict[str, Any]:
    """Queue one grading-preparation job for each converted student paper.

    The API schedules this coordinator after all preprocessing jobs have
    reached a terminal state.  Failed student submissions are skipped, while
    every ``ready_for_grading`` sibling continues independently.
    """

    _validate_stable_id(batch_id, "batch_id")
    runtime = _default_worker_runtime()
    batch = dict(runtime.repository.get_batch(batch_id))

    from .config import grading_policy_payload, settings
    from .queueing import BatchQueueOrchestrator, RedisQueueTransport
    policy = batch.get("grading_policy") or grading_policy_payload(settings)

    # Provider Batch readiness counts every declared student.  Represent a
    # preprocessing failure as a durable failed grading job so that one bad PDF
    # cannot prevent successfully converted siblings from being submitted.
    for submission in runtime.repository.list_submissions(batch_id):
        if submission.get("status") == "ready_for_grading":
            continue
        if submission.get("status") != "failed":
            _mark_submission_failed(
                runtime.repository,
                str(submission["id"]),
                "preprocessing_incomplete",
                "This student submission did not complete preprocessing.",
            )
        failed_job_id = runtime.repository.create_grading_job(
            submission_id=str(submission["id"]),
            marking_scheme_id=str(batch["marking_scheme_id"]),
            prompt_version=str(policy["prompt_version"]),
            model_id=str(policy["primary_model"]),
            route="primary",
            reasoning_effort=str(policy["primary_reasoning_effort"]),
            policy_version=str(policy["policy_version"]),
        )
        failed_job = runtime.repository.get_grading_job(failed_job_id)
        if failed_job["status"] not in {"failed", "draft_ready"}:
            _mark_grading_job_failed(
                runtime.repository,
                failed_job_id,
                "preprocessing_failed",
                "This student submission could not be prepared for grading.",
            )

    transport = RedisQueueTransport.from_url(
        settings.redis_url,
        queue_name=settings.grading_queue_name,
    )
    transport_ids = BatchQueueOrchestrator(
        repository=runtime.repository,
        queue=transport,
    ).enqueue_grading(
        batch_id=batch_id,
        marking_scheme_id=str(batch["marking_scheme_id"]),
        prompt_version=str(policy["prompt_version"]),
        model_id=str(policy["primary_model"]),
        route="primary",
        reasoning_effort=str(policy["primary_reasoning_effort"]),
        policy_version=str(policy["policy_version"]),
    )
    if not transport_ids:
        runtime.repository.refresh_batch_status(batch_id)
    ready_count = sum(
        submission.get("status") == "ready_for_grading"
        for submission in runtime.repository.list_submissions(batch_id)
    )
    return {
        "batch_id": batch_id,
        "status": "grading_jobs_queued" if transport_ids else "no_ready_students",
        "ready_submission_count": ready_count,
        "queued_grading_job_count": len(transport_ids),
    }


def prepare_grading_job(grading_job_id: str) -> dict[str, Any]:
    """Delegate one offline request preparation to the Batch API module."""

    _validate_stable_id(grading_job_id, "grading_job_id")
    runtime = _default_worker_runtime()
    batch_id: str | None = None
    model_id: str | None = None
    try:
        from .openai_batch import prepare_grading_request

        job = runtime.repository.get_grading_job(grading_job_id)
        batch_id = str(job["batch_id"])
        model_id = str(job["model_id"])
        batch = runtime.repository.get_batch(batch_id)
        from .config import grading_policy_payload

        policy = batch.get("grading_policy") or grading_policy_payload(
            _worker_settings()
        )
        return dict(
            prepare_grading_request(
                grading_job_id=grading_job_id,
                repository=runtime.repository,
                artifact_root=runtime.artifact_root,
                image_detail=str(policy["image_detail"]),
            )
        )
    except Exception as exc:
        try:
            runtime.repository.mark_grading_needs_review(
                grading_job_id,
                error_code="grading_request_preparation_failed",
                error_message=(
                    "The student grading request could not be prepared; "
                    "manual review is required."
                ),
            )
        except Exception:
            _mark_grading_job_failed(
                runtime.repository,
                grading_job_id,
                "grading_request_preparation_failed",
                "The student grading request could not be prepared.",
            )
        raise WorkerJobError(
            "The student grading request could not be prepared."
        ) from exc
    finally:
        if batch_id is not None and model_id is not None:
            _enqueue_provider_submit_if_ready(
                runtime.repository,
                batch_id,
                model_id,
            )


def submit_openai_batch_job(
    batch_id: str,
    model_id: str,
) -> dict[str, Any]:
    """Delegate provider submission, then queue polling by local record ID."""

    _validate_stable_id(batch_id, "batch_id")
    _validate_model_id(model_id)
    runtime = _default_worker_runtime()
    try:
        from .openai_batch import submit_prepared_batch

        result = dict(
            submit_prepared_batch(
                batch_id=batch_id,
                model_id=model_id,
                repository=runtime.repository,
                artifact_root=runtime.artifact_root,
            )
        )
        local_id = result.get("provider_batch_record_id")
        if isinstance(local_id, str) and result.get("provider_batch_id"):
            result["poll_status"] = _enqueue_provider_poll(local_id)
        return result
    except Exception as exc:
        raise WorkerJobError(
            "The grading batch could not be submitted to the provider."
        ) from exc


def poll_openai_batch_job(provider_batch_id: str) -> dict[str, Any]:
    """Delegate one poll/import and let RQ retry non-terminal statuses."""

    _validate_stable_id(provider_batch_id, "provider_batch_id")
    runtime = _default_worker_runtime()
    try:
        from .openai_batch import poll_and_import_batch

        local_provider = runtime.repository.get_provider_batch(
            provider_batch_id
        )
        batch = runtime.repository.get_batch(
            str(local_provider["batch_id"])
        )
        from .config import grading_policy_payload

        policy = batch.get("grading_policy") or grading_policy_payload(
            _worker_settings()
        )
        result = dict(
            poll_and_import_batch(
                provider_batch_id=provider_batch_id,
                repository=runtime.repository,
                artifact_root=runtime.artifact_root,
                review_model_id=str(policy["review_model"]),
                review_reasoning_effort=str(
                    policy["review_reasoning_effort"]
                ),
                policy_version=str(policy["policy_version"]),
                medium_confidence_count=int(
                    policy["medium_confidence_count"]
                ),
            )
        )
        if result.get("status") not in {
            "completed",
            "failed",
            "expired",
            "cancelled",
        }:
            raise ProviderBatchPending(
                "The asynchronous grading batch is still processing."
            )
        review_job_ids = result.get("review_job_ids")
        if isinstance(review_job_ids, list) and review_job_ids:
            result["review_queue"] = _enqueue_review_jobs(
                runtime.repository,
                [str(item) for item in review_job_ids],
            )
        return result
    except ProviderBatchPending:
        raise
    except Exception as exc:
        raise WorkerJobError(
            "The grading batch status could not be refreshed."
        ) from exc


def _worker_settings() -> Any:
    from .config import settings

    return settings


def _enqueue_provider_poll(provider_batch_record_id: str) -> str:
    settings = _worker_settings()
    try:
        from .queueing import RedisQueueTransport, RqPolicy

        first_interval = max(
            30,
            int(getattr(settings, "provider_batch_poll_seconds", 60)),
        )
        # Batch completion may take up to 24 hours.  RQ owns the waits; workers
        # never block or sleep between provider status checks.
        intervals = (
            first_interval,
            300,
            *((900,) * 96),
        )
        queue = RedisQueueTransport.from_url(
            settings.redis_url,
            queue_name=settings.provider_batch_queue_name,
            policy=RqPolicy(
                job_timeout_seconds=300,
                retry_intervals_seconds=intervals,
            ),
        )
        return queue.enqueue(
            "backend.workers.poll_openai_batch_job",
            provider_batch_id=provider_batch_record_id,
        )
    except Exception:
        # The external Batch ID is already durable, so status can still be
        # refreshed through the API or by idempotently rerunning this scheduler.
        return "manual_refresh_required"


def _enqueue_provider_submit_if_ready(
    repository: Any,
    batch_id: str,
    model_id: str,
) -> str:
    """Backstop the dependency coordinator after the last preparation settles."""

    try:
        if not repository.grading_batch_is_ready_for_provider(
            batch_id,
            model_id=model_id,
        ):
            return "not_ready"
        settings = _worker_settings()
        from .queueing import RedisQueueTransport

        queue = RedisQueueTransport.from_url(
            settings.redis_url,
            queue_name=settings.provider_batch_queue_name,
        )
        return queue.enqueue(
            "backend.workers.submit_openai_batch_job",
            batch_id=batch_id,
            model_id=model_id,
        )
    except Exception:
        # Prepared requests are durable and remain available to the explicit
        # retry endpoint if Redis is temporarily unavailable.
        return "manual_retry_required"


def _enqueue_review_jobs(
    repository: Any,
    grading_job_ids: list[str],
) -> dict[str, Any]:
    settings = _worker_settings()
    try:
        from .queueing import BatchQueueOrchestrator, RedisQueueTransport

        transport = RedisQueueTransport.from_url(
            settings.redis_url,
            queue_name=settings.grading_queue_name,
        )
        transport_ids = BatchQueueOrchestrator(
            repository=repository,
            queue=transport,
        ).enqueue_existing_grading_jobs(grading_job_ids)
        return {
            "status": "queued" if transport_ids else "already_queued",
            "count": len(transport_ids),
        }
    except Exception:
        return {
            "status": "manual_retry_required",
            "count": 0,
        }


@lru_cache(maxsize=1)
def _default_worker_runtime() -> WorkerRuntime:
    # These imports are intentionally inside the factory: RQ process import,
    # API startup, and syntax tests must not initialize services.
    from .batch_repository import BatchRepository
    from .config import settings

    repository = BatchRepository(settings.database_path)
    repository.initialize()
    artifact_root = Path(settings.artifact_root).resolve()
    converter = PdfToImageConverter(
        dpi=int(settings.render_dpi),
        maximum_pages=int(settings.maximum_pdf_pages),
    )
    return WorkerRuntime(
        repository=repository,
        artifact_root=artifact_root,
        converter=converter,
    )


def _validate_stable_id(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise WorkerJobError(f"{label} must be a stable database identifier.")
    if len(value) > 128 or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise WorkerJobError(f"{label} has an invalid identifier format.")


def _validate_model_id(value: str) -> None:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", value)
        or ".." in value
    ):
        raise WorkerJobError("model_id has an invalid identifier format.")


def _path_token(stable_id: str) -> str:
    _validate_stable_id(stable_id, "database identifier")
    # A one-way token avoids placing even domain identifiers into paths while
    # retaining stable, collision-resistant directory association.
    # 96 bits is collision-resistant for this temporary local store while
    # keeping generated Windows paths below common legacy path limits.
    return hashlib.sha256(stable_id.encode("utf-8")).hexdigest()[:24]


def _submission_pdf_path(submission: Mapping[str, Any]) -> Path:
    raw_path = submission.get("source_pdf_path")
    if not isinstance(raw_path, str) or not raw_path:
        raise WorkerJobError(
            "The submission has no registered source PDF artifact."
        )
    return Path(raw_path)


def _validate_source_pdf(source_path: Path) -> None:
    if not source_path.is_file():
        raise WorkerJobError("The registered student PDF is missing.")
    try:
        with source_path.open("rb") as source:
            header = source.read(5)
    except OSError as exc:
        raise WorkerJobError(
            "The registered student PDF cannot be read."
        ) from exc
    if header != b"%PDF-":
        raise WorkerJobError(
            "The registered student file is not a valid PDF."
        )


def _submission_profile(
    repository: Any,
    submission: Mapping[str, Any],
) -> dict[str, Any]:
    raw_profile = submission.get("profile")
    if isinstance(raw_profile, Mapping):
        return dict(raw_profile)
    raw_json = submission.get("profile_json")
    if isinstance(raw_json, str):
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise RepositoryCapabilityError(
                "Stored student-profile JSON is invalid."
            ) from exc
        if isinstance(parsed, dict):
            return parsed

    get_student = getattr(repository, "get_student", None)
    get_batch = getattr(repository, "get_batch", None)
    if not callable(get_student) or not callable(get_batch):
        raise RepositoryCapabilityError(
            "The repository cannot load the student profile."
        )
    student = dict(get_student(str(submission["student_id"])))
    batch = dict(get_batch(str(submission["batch_id"])))
    return {
        "schema_version": "1.0",
        "student_id": str(student["id"]),
        "student_name": str(
            student.get("student_name", student.get("name", ""))
        ),
        "registration_number": str(
            student.get(
                "registration_number",
                student.get("registration", ""),
            )
        ),
        "batch_id": str(batch["id"]),
        "paper_number": str(batch["paper_number"]),
        "grade_level": str(batch["grade_level"]),
        "board": str(batch.get("board", batch.get("exam_board", ""))),
        "teacher_name": str(batch["teacher_name"]),
        "class_section": str(batch.get("class_section", "")),
        "source_filename": str(submission.get("source_filename", "")),
    }


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    ).encode("utf-8")
    with temporary.open("wb") as destination:
        destination.write(encoded)
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(temporary, path)


def _artifact_records(
    *,
    pages: Sequence[PdfPage],
    profile_path: Path,
    staging_root: Path,
    published_root: Path,
    processing_run_id: str,
) -> list[dict[str, Any]]:
    def published_path(staging_path: Path | str) -> Path:
        path = Path(staging_path)
        try:
            relative = path.resolve().relative_to(staging_root.resolve())
        except ValueError as exc:
            raise WorkerJobError(
                "A generated artifact escaped its processing directory."
            ) from exc
        return (published_root / relative).resolve()

    records: list[dict[str, Any]] = []
    final_profile_path = published_path(profile_path)
    records.append(
        {
            "artifact_type": "profile_json",
            "page_number": None,
            "ordinal": 0,
            "file_path": str(final_profile_path),
            "sha256": _sha256_file(final_profile_path),
            "bbox": None,
            "confidence": None,
            "metadata": {
                "processing_run_id": processing_run_id,
            },
        }
    )
    for page in pages:
        final_path = published_path(page.image_path)
        records.append(
            {
                "artifact_type": "page",
                "page_number": page.page_number,
                "ordinal": page.page_number,
                "file_path": str(final_path),
                "sha256": _sha256_file(final_path),
                "bbox": None,
                "confidence": None,
                "metadata": {
                    "processing_run_id": processing_run_id,
                    "width": page.width,
                    "height": page.height,
                    "source": "complete_rendered_page",
                },
            }
        )
    return records


def _replace_submission_artifacts(
    repository: Any,
    submission_id: str,
    artifacts: list[dict[str, Any]],
) -> None:
    replace = getattr(repository, "replace_submission_artifacts", None)
    if callable(replace):
        replace(submission_id=submission_id, artifacts=artifacts)
        return
    add = getattr(repository, "add_submission_artifact", None)
    if callable(add):
        for artifact in artifacts:
            add(submission_id=submission_id, **artifact)
        return
    raise RepositoryCapabilityError(
        "The repository cannot persist submission artifacts."
    )


def _list_submission_artifacts(
    repository: Any,
    submission_id: str,
) -> list[dict[str, Any]]:
    method = getattr(repository, "list_submission_artifacts", None)
    if not callable(method):
        return []
    return [dict(item) for item in method(submission_id)]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise WorkerJobError(
            "A generated artifact could not be verified."
        ) from exc
    return digest.hexdigest()


def _remove_owned_staging_directory(path: Path, artifact_root: Path) -> None:
    try:
        resolved_path = path.resolve()
        resolved_root = artifact_root.resolve()
        resolved_path.relative_to(resolved_root)
    except (OSError, ValueError):
        return
    if not resolved_path.name.startswith(".staging-"):
        return
    shutil.rmtree(resolved_path, ignore_errors=True)


def _safe_processing_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, PdfConversionError):
        return (
            "pdf_conversion_failed",
            "The student PDF could not be converted into page images.",
        )
    if isinstance(exc, RepositoryCapabilityError):
        return (
            "artifact_persistence_failed",
            "The processed student artifacts could not be stored.",
        )
    if isinstance(exc, WorkerJobError):
        return (
            "submission_validation_failed",
            str(exc),
        )
    return (
        "submission_processing_failed",
        "The student submission could not be processed.",
    )


def _mark_submission_failed(
    repository: Any,
    submission_id: str,
    error_code: str,
    error_message: str,
) -> None:
    try:
        repository.transition_submission(
            submission_id,
            "failed",
            error_code=error_code,
            error_message=error_message,
        )
    except Exception:
        return


def _mark_grading_job_failed(
    repository: Any,
    grading_job_id: str,
    error_code: str,
    error_message: str,
) -> None:
    try:
        repository.transition_grading_job(
            grading_job_id,
            "failed",
            error_code=error_code,
            error_message=error_message,
        )
    except Exception:
        return
