"""FastAPI entry point for marking-scheme and student-batch modules."""

from __future__ import annotations

import hashlib
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .batch_repository import BatchNotFoundError, BatchRepository
from .batch_service import BatchService, BatchValidationError, StudentPdfUpload
from .config import grading_policy_payload, settings
from .costing import CostCalculationError, calculate_batch_cost
from .models.marking_scheme_parser import MarkingSchemeParser
from .models.native_pdf_extractor import HybridDocumentExtractor, NativePdfExtractor
from .models.pdf_to_image import PdfToImageConverter
from .models.trocr_extractor import TrOCRExtractor
from .repository import MarkingSchemeRepository
from .queueing import (
    GRADING_DISPATCH_TASK,
    BatchQueueOrchestrator,
    RedisQueueTransport,
)
from .report_service import (
    ReportPipelineError,
    generate_report_for_result,
    safe_report_filename,
)
from .runtime_workers import RuntimeWorkerSupervisor
from .service import MarkingSchemeService, ProcessingError


@lru_cache(maxsize=1)
def get_repository() -> MarkingSchemeRepository:
    repository = MarkingSchemeRepository(settings.database_path)
    repository.initialize()
    return repository


@lru_cache(maxsize=1)
def get_service() -> MarkingSchemeService:
    return MarkingSchemeService(
        repository=get_repository(),
        converter=PdfToImageConverter(settings.render_dpi, settings.maximum_pdf_pages),
        extractor=HybridDocumentExtractor(
            native_extractor=NativePdfExtractor(),
            ocr_extractor=TrOCRExtractor(settings.trocr_model),
        ),
        parser=MarkingSchemeParser(),
        artifact_root=settings.artifact_root,
        maximum_upload_mb=settings.maximum_upload_mb,
    )


@lru_cache(maxsize=1)
def get_batch_repository() -> BatchRepository:
    repository = BatchRepository(settings.database_path)
    repository.initialize()
    return repository


@lru_cache(maxsize=1)
def get_batch_service() -> BatchService:
    return BatchService(
        repository=get_batch_repository(),
        artifact_root=settings.artifact_root / "student_batches",
        maximum_upload_mb=settings.maximum_upload_mb,
        maximum_pdf_pages=settings.maximum_pdf_pages,
    )


@lru_cache(maxsize=1)
def get_preprocessing_orchestrator() -> BatchQueueOrchestrator:
    transport = RedisQueueTransport.from_url(
        settings.redis_url,
        queue_name=settings.preprocessing_queue_name,
    )
    return BatchQueueOrchestrator(get_batch_repository(), transport)


@lru_cache(maxsize=1)
def get_grading_orchestrator() -> BatchQueueOrchestrator:
    transport = RedisQueueTransport.from_url(
        settings.redis_url,
        queue_name=settings.grading_queue_name,
    )
    return BatchQueueOrchestrator(get_batch_repository(), transport)


@lru_cache(maxsize=1)
def get_provider_batch_transport() -> RedisQueueTransport:
    return RedisQueueTransport.from_url(
        settings.redis_url,
        queue_name=settings.provider_batch_queue_name,
    )


@lru_cache(maxsize=1)
def get_runtime_worker_supervisor() -> RuntimeWorkerSupervisor:
    return RuntimeWorkerSupervisor(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_repository()
    get_batch_repository()
    supervisor = get_runtime_worker_supervisor()
    supervisor.start()
    try:
        yield
    finally:
        supervisor.stop()


app = FastAPI(
    title="AI Examiner API",
    version="0.2.0",
    description="Marking-scheme ingestion and queued student grading",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    runtime = get_runtime_worker_supervisor()
    runtime.ensure_running()
    return {
        "status": "ok",
        "module": "marking-scheme-and-batch-intake",
        "queue_runtime": runtime.status(),
    }


def _public_marking_scheme(record: dict[str, Any]) -> dict[str, Any]:
    """Remove repository-only storage metadata from API responses."""

    public = dict(record)
    public.pop("source_pdf_path", None)
    structured = public.get("structured_scheme")
    if isinstance(structured, dict):
        canonical = structured.get("paper_number")
        if isinstance(canonical, str) and canonical.strip():
            public["upload_reference"] = public.get("paper_number")
            public["paper_number"] = canonical.strip()
    return public


@app.get("/api/marking-schemes")
def list_marking_schemes() -> list[dict]:
    return [
        _public_marking_scheme(record)
        for record in get_repository().list_latest()
    ]


@app.get("/api/marking-schemes/{paper_number:path}")
def get_marking_scheme(paper_number: str) -> dict:
    result = get_repository().get_latest(paper_number)
    if result is None:
        raise HTTPException(status_code=404, detail="No marking scheme exists for that paper number.")
    return _public_marking_scheme(result)


@app.post("/api/marking-schemes/process")
def process_marking_scheme(
    paper_number: Annotated[str, Form()],
    file: Annotated[UploadFile, File()],
) -> dict:
    try:
        return _public_marking_scheme(
            get_service().process(
                paper_number,
                file.filename or "upload.pdf",
                file.file,
            )
        )
    except ProcessingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        file.file.close()


def _public_batch_response(batch_id: str) -> dict[str, Any]:
    repository = get_batch_repository()
    batch = repository.get_batch(batch_id)
    students: list[dict[str, Any]] = []
    for submission in repository.list_submissions(batch_id):
        result = repository.get_grading_result_for_submission(submission["id"])
        report = repository.get_report_for_submission(submission["id"])
        report_is_downloadable = bool(
            report
            and report["status"] == "ready"
            and not report["requires_review"]
        )
        students.append(
            {
                "id": submission["student_id"],
                "submission_id": submission["id"],
                "student_name": submission["student_name"],
                "registration_number": submission["registration_number"],
                "source_filename": submission["source_filename"],
                "status": submission["status"],
                "current_stage": submission["status"],
                "error_code": submission["error_code"],
                "error_message": submission["error_message"],
                "report_requires_review": (
                    result["requires_review"] if result else None
                ),
                "report_model_id": result["model_id"] if result else None,
                "report_id": report["id"] if report else None,
                "report_status": report["status"] if report else None,
                "report_page_count": (
                    report["page_count"] if report else None
                ),
                "report_file_size_bytes": (
                    report["file_size_bytes"] if report else None
                ),
                "report_error_message": (
                    report["error_message"] if report else None
                ),
                "report_download_url": (
                    f"/api/reports/{report['id']}/download"
                    if report_is_downloadable
                    else None
                ),
                "created_at": submission["created_at"],
                "updated_at": submission["updated_at"],
            }
        )
    provider_runs = repository.list_provider_batches(batch_id)
    try:
        cost_summary = calculate_batch_cost(
            provider_runs,
            grading_attempts=repository.list_grading_attempts_for_batch(
                batch_id
            ),
            usd_to_pkr=settings.usd_to_pkr,
            pricing_overrides_json=settings.openai_batch_pricing_json,
        )
    except CostCalculationError:
        cost_summary = {
            "currency": "PKR",
            "calculation_status": "configuration_error",
            "is_estimate": True,
            "usd_to_pkr": None,
            "total_usd": 0,
            "total_pkr": 0,
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "cache_write_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "models": [],
            "unpriced_models": [],
            "pricing_basis": "Pricing configuration requires correction",
        }
    return {
        "id": batch["id"],
        "status": batch["status"],
        "teacher_name": batch["teacher_name"],
        "exam_board": batch["exam_board"],
        "grade_level": batch["grade_level"],
        "class_section": batch["class_section"],
        "batch_size": batch["batch_size"],
        "marking_scheme_id": batch["marking_scheme_id"],
        "paper_number": batch["paper_number"],
        "prompt_version": batch["prompt_version"],
        "grading_policy": batch.get("grading_policy"),
        "students": students,
        "cost_summary": cost_summary,
        "provider_batches": [
            {
                "id": run["id"],
                "status": run["status"],
                "provider_batch_id": run["provider_batch_id"],
                "prompt_version": run["prompt_version"],
                "model_id": run["model_id"],
                "run_number": run["run_number"],
                "error_code": run["error_code"],
                "error_message": run["error_message"],
                "created_at": run["created_at"],
                "updated_at": run["updated_at"],
            }
            for run in provider_runs
        ],
        "error_code": batch["error_code"],
        "error_message": batch["error_message"],
        "created_at": batch["created_at"],
        "updated_at": batch["updated_at"],
    }


def _schedule_grading_after_preprocessing(
    batch_id: str, preprocessing_ids: list[str]
) -> str:
    if not preprocessing_ids:
        raise RuntimeError("No preprocessing jobs were queued.")
    enqueue_after = getattr(get_grading_orchestrator().queue, "enqueue_after", None)
    if not callable(enqueue_after):
        raise RuntimeError("The grading queue does not support dependencies.")
    return str(
        enqueue_after(
            GRADING_DISPATCH_TASK,
            dependency_ids=preprocessing_ids,
            batch_id=batch_id,
        )
    )


@app.post("/api/batches", status_code=status.HTTP_202_ACCEPTED)
def create_student_batch(
    exam_board: Annotated[str, Form()],
    grade_level: Annotated[str, Form()],
    batch_size: Annotated[int, Form()],
    teacher_name: Annotated[str, Form()],
    class_section: Annotated[str, Form()],
    marking_scheme_id: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
) -> dict[str, Any]:
    if batch_size > settings.maximum_batch_size:
        raise HTTPException(
            status_code=422,
            detail=f"Batch size cannot exceed {settings.maximum_batch_size}.",
        )
    repository = get_batch_repository()
    batch_id: str | None = None
    try:
        get_runtime_worker_supervisor().ensure_running()
        batch_id = repository.create_batch(
            paper_number=None,
            marking_scheme_id=marking_scheme_id,
            grade_level=grade_level,
            board=exam_board,
            batch_size=batch_size,
            teacher_name=teacher_name,
            class_section=class_section,
            grading_policy=grading_policy_payload(),
        )
        get_batch_service().register_student_pdfs(
            batch_id,
            [
                StudentPdfUpload(
                    source_filename=upload.filename or "student.pdf",
                    source_stream=upload.file,
                )
                for upload in files
            ],
        )
        transport_ids = get_preprocessing_orchestrator().enqueue_preprocessing(
            batch_id
        )
        if transport_ids:
            try:
                _schedule_grading_after_preprocessing(batch_id, transport_ids)
                repository.transition_batch(batch_id, "queued")
            except Exception:
                repository.transition_batch(
                    batch_id,
                    "failed",
                    error_code="queue_chain_failed",
                    error_message=(
                        "Student PDFs were stored, but the grading coordinator "
                        "could not be queued. Retry this batch after Redis is available."
                    ),
                )
        else:
            repository.transition_batch(
                batch_id,
                "failed",
                error_code="queue_enqueue_failed",
                error_message=(
                    "The batch was stored but could not be queued. Start Redis "
                    "and retry processing from this batch."
                ),
            )
        return _public_batch_response(batch_id)
    except (BatchValidationError, ValueError) as exc:
        if batch_id is not None:
            repository.delete_empty_batch(batch_id)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        for upload in files:
            upload.file.close()


@app.get("/api/batches/{batch_id}")
def get_student_batch(batch_id: str) -> dict[str, Any]:
    try:
        get_runtime_worker_supervisor().ensure_running()
        return _public_batch_response(batch_id)
    except BatchNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch not found.") from exc


def _verified_report_path(report: dict[str, Any]) -> Path:
    raw_path = report.get("pdf_path")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("The report file is unavailable.")
    allowed_root = (settings.artifact_root / "reports").resolve()
    path = Path(raw_path).resolve()
    path.relative_to(allowed_root)
    if not path.is_file():
        raise ValueError("The report file is unavailable.")
    expected_size = report.get("file_size_bytes")
    if not isinstance(expected_size, int) or path.stat().st_size != expected_size:
        raise ValueError("The report file failed integrity verification.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError("The report file failed integrity verification.")
        stream.seek(0)
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != report.get("sha256"):
        raise ValueError("The report file failed integrity verification.")
    return path


@app.get("/api/reports/{report_id}/download")
def download_report(report_id: UUID) -> FileResponse:
    repository = get_batch_repository()
    try:
        report = repository.get_report_artifact(str(report_id))
    except BatchNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Report not found.") from exc
    if report["status"] != "ready":
        raise HTTPException(
            status_code=409,
            detail="The report is not ready for download.",
        )
    if report["requires_review"]:
        raise HTTPException(
            status_code=403,
            detail="This report requires human approval before download.",
        )
    try:
        path = _verified_report_path(report)
    except (OSError, ValueError):
        repository.mark_report_failed(
            str(report_id),
            error_code="report_integrity_failed",
            error_message=(
                "The stored report failed integrity verification and must be "
                "regenerated."
            ),
        )
        raise HTTPException(
            status_code=409,
            detail="The report failed integrity verification.",
        ) from None
    filename = safe_report_filename(
        str(report["student_name"]),
        str(report["registration_number"]),
        str(report["paper_number"]),
    )
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=filename,
        headers={
            "Cache-Control": "private, no-store, max-age=0",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox",
        },
    )


@app.post(
    "/api/reports/{report_id}/retry",
    status_code=status.HTTP_202_ACCEPTED,
)
def retry_report(report_id: UUID) -> dict[str, Any]:
    repository = get_batch_repository()
    try:
        report = repository.get_report_artifact(str(report_id))
        generated = generate_report_for_result(
            str(report["grading_result_id"]),
            repository=repository,
            artifact_root=settings.artifact_root,
        )
        return {
            "id": generated["id"],
            "status": generated["status"],
            "page_count": generated["page_count"],
            "file_size_bytes": generated["file_size_bytes"],
        }
    except BatchNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Report not found.") from exc
    except ReportPipelineError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/batches/{batch_id}/process", status_code=status.HTTP_202_ACCEPTED)
def retry_student_batch(batch_id: str) -> dict[str, Any]:
    repository = get_batch_repository()
    try:
        get_runtime_worker_supervisor().ensure_running()
        batch = repository.get_batch(batch_id)
        preprocessing = get_preprocessing_orchestrator().enqueue_preprocessing(
            batch_id
        )
        grading: list[str] = []
        provider_submit: list[str] = []
        if preprocessing:
            _schedule_grading_after_preprocessing(batch_id, preprocessing)
        else:
            policy = batch.get("grading_policy") or grading_policy_payload()
            pending_review_ids = [
                str(job["id"])
                for job in repository.list_grading_jobs(batch_id)
                if str(job.get("route") or "") == "review"
                and str(job.get("status") or "") in {"created", "failed"}
            ]
            if pending_review_ids:
                grading = get_grading_orchestrator().enqueue_existing_grading_jobs(
                    pending_review_ids
                )
            else:
                grading = get_grading_orchestrator().enqueue_grading(
                    batch_id=batch_id,
                    marking_scheme_id=batch["marking_scheme_id"],
                    prompt_version=str(policy["prompt_version"]),
                    model_id=str(policy["primary_model"]),
                    route="primary",
                    reasoning_effort=str(
                        policy["primary_reasoning_effort"]
                    ),
                    policy_version=str(policy["policy_version"]),
                )
            if not grading:
                prepared_models = {
                    str(job["model_id"])
                    for job in repository.list_prepared_grading_jobs(batch_id)
                }
                for prepared_model in sorted(prepared_models):
                    if repository.grading_batch_is_ready_for_provider(
                        batch_id,
                        model_id=prepared_model,
                    ):
                        provider_submit.append(
                            get_provider_batch_transport().enqueue(
                                "backend.workers.submit_openai_batch_job",
                                batch_id=batch_id,
                                model_id=prepared_model,
                            )
                        )
        if preprocessing or grading or provider_submit:
            repository.transition_batch(batch_id, "queued")
        else:
            repository.refresh_batch_status(batch_id)
        return _public_batch_response(batch_id)
    except BatchNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch not found.") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="The batch queue is unavailable; the stored batch can be retried.",
        ) from exc


@app.post(
    "/api/provider-batches/{provider_batch_record_id}/refresh",
    status_code=status.HTTP_202_ACCEPTED,
)
def refresh_provider_batch(provider_batch_record_id: str) -> dict[str, str]:
    try:
        get_batch_repository().get_provider_batch(provider_batch_record_id)
        transport_id = get_provider_batch_transport().enqueue(
            "backend.workers.poll_openai_batch_job",
            provider_batch_id=provider_batch_record_id,
        )
        return {
            "provider_batch_record_id": provider_batch_record_id,
            "transport_job_id": transport_id,
            "status": "queued",
        }
    except BatchNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Provider batch not found.") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="The provider-status refresh could not be queued.",
        ) from exc
