"""Durable, idempotent handoff from validated grading JSON to report PDF."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from .report_generator import (
    ReportGenerationError,
    build_report_data,
    render_report_pdf,
)


class ReportPipelineError(RuntimeError):
    """Safe report-pipeline failure that contains no student content."""


_STABLE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")


def _stable_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _STABLE_ID.fullmatch(value):
        raise ReportPipelineError(f"{label} is invalid.")
    return value


def _token(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise ReportPipelineError(
            "The generated report could not be verified."
        ) from exc
    return digest.hexdigest()


def _controlled_report_path(
    artifact_root: str | Path,
    *,
    batch_id: str,
    submission_id: str,
    report_id: str,
) -> Path:
    root = Path(artifact_root).resolve() / "reports"
    destination = (
        root
        / _token(_stable_id(batch_id, "batch_id"))
        / _token(_stable_id(submission_id, "submission_id"))
        / f"{_stable_id(report_id, 'report_id')}.pdf"
    ).resolve()
    try:
        destination.relative_to(root.resolve())
    except ValueError as exc:
        raise ReportPipelineError(
            "The report destination escaped controlled storage."
        ) from exc
    return destination


def _document_metadata(scheme: Mapping[str, Any]) -> dict[str, Any]:
    structured = scheme.get("structured_scheme")
    if not isinstance(structured, Mapping):
        return {}
    metadata = structured.get("document_metadata")
    return dict(metadata) if isinstance(metadata, Mapping) else {}


def _report_envelope(
    *,
    result: Mapping[str, Any],
    submission: Mapping[str, Any],
    batch: Mapping[str, Any],
    scheme: Mapping[str, Any],
) -> dict[str, Any]:
    grading_result = result.get("result")
    profile = submission.get("profile")
    if not isinstance(grading_result, Mapping):
        raise ReportPipelineError(
            "The selected grading result JSON is unavailable."
        )
    if not isinstance(profile, Mapping):
        raise ReportPipelineError("The stored student profile is unavailable.")
    metadata = _document_metadata(scheme)
    paper_title = (
        metadata.get("paper")
        or metadata.get("paper_code")
        or batch.get("paper_number")
    )
    return {
        "student_profile": dict(profile),
        "exam": {
            "subject": metadata.get("subject") or "Examination",
            "exam_board": (
                metadata.get("board")
                or batch.get("exam_board")
                or batch.get("board")
            ),
            "grade_level": (
                metadata.get("qualification") or batch.get("grade_level")
            ),
            "paper_title": paper_title,
            "paper_number": batch.get("paper_number"),
            "examination_series": metadata.get("series"),
            "teacher_name": batch.get("teacher_name"),
            "class_section": batch.get("class_section"),
        },
        "grading_result": dict(grading_result),
        "report_requires_review": bool(result.get("requires_review")),
    }


def _verified_existing_report(
    record: Mapping[str, Any],
    controlled_root: Path,
) -> dict[str, Any] | None:
    if record.get("status") != "ready":
        return None
    raw_path = record.get("pdf_path")
    if not isinstance(raw_path, str) or not raw_path:
        return None
    path = Path(raw_path).resolve()
    try:
        path.relative_to(controlled_root.resolve())
    except ValueError:
        return None
    if not path.is_file() or path.stat().st_size != record.get("file_size_bytes"):
        return None
    if _sha256(path) != record.get("sha256"):
        return None
    return {
        "id": str(record["id"]),
        "status": "ready",
        "page_count": int(record["page_count"]),
        "file_size_bytes": int(record["file_size_bytes"]),
    }


def generate_report_for_result(
    grading_result_id: str,
    *,
    repository: Any,
    artifact_root: str | Path,
) -> dict[str, Any]:
    """Render one selected result and persist only verified PDF metadata."""

    result_id = _stable_id(grading_result_id, "grading_result_id")
    report_id = str(repository.claim_report_artifact(result_id))
    record = dict(repository.get_report_artifact(report_id))
    controlled_root = Path(artifact_root).resolve() / "reports"
    existing = _verified_existing_report(record, controlled_root)
    if existing is not None:
        return existing
    if record.get("status") == "ready":
        repository.mark_report_failed(
            report_id,
            error_code="report_integrity_failed",
            error_message=(
                "The stored report failed integrity verification and must be "
                "regenerated."
            ),
        )
        report_id = str(repository.claim_report_artifact(result_id))

    try:
        result = dict(repository.get_grading_result(result_id))
        submission = dict(
            repository.get_submission(str(result["submission_id"]))
        )
        batch = dict(repository.get_batch(str(submission["batch_id"])))
        scheme = dict(
            repository.get_marking_scheme(str(result["marking_scheme_id"]))
        )
        destination = _controlled_report_path(
            artifact_root,
            batch_id=str(batch["id"]),
            submission_id=str(submission["id"]),
            report_id=report_id,
        )
        envelope = _report_envelope(
            result=result,
            submission=submission,
            batch=batch,
            scheme=scheme,
        )
        rendered = render_report_pdf(
            build_report_data(envelope),
            destination,
        )
        size = rendered.stat().st_size
        page_count = len(PdfReader(rendered).pages)
        digest = _sha256(rendered)
        repository.mark_report_ready(
            report_id,
            pdf_path=str(rendered),
            sha256=digest,
            file_size_bytes=size,
            page_count=page_count,
        )
        return {
            "id": report_id,
            "status": "ready",
            "page_count": page_count,
            "file_size_bytes": size,
        }
    except Exception as exc:
        try:
            repository.mark_report_failed(
                report_id,
                error_code="report_generation_failed",
                error_message=(
                    "The validated grading result could not be rendered into "
                    "a PDF report."
                ),
            )
        except Exception:
            pass
        if isinstance(exc, ReportPipelineError):
            raise
        if isinstance(exc, ReportGenerationError):
            raise ReportPipelineError(
                "The validated grading result could not be rendered."
            ) from exc
        raise ReportPipelineError(
            "The report pipeline failed after grading completed."
        ) from exc


def safe_report_filename(
    student_name: str,
    registration_number: str,
    paper_number: str,
) -> str:
    """Create a bounded attachment name without trusting profile text."""

    base = "_".join(
        part
        for part in (
            student_name.strip(),
            registration_number.strip(),
            paper_number.strip(),
            "examiner_report",
        )
        if part
    )
    cleaned = _SAFE_FILENAME.sub("_", base).strip("._-")[:120]
    return f"{cleaned or 'examiner_report'}.pdf"


__all__ = [
    "ReportPipelineError",
    "generate_report_for_result",
    "safe_report_filename",
]
