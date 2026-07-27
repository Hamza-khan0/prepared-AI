"""Atomic intake service for teacher metadata and labelled student PDFs."""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pymupdf

from .batch_repository import BatchNotFoundError, BatchRepository
from .student_profiles import StudentFilenameError, parse_student_filename


class BatchValidationError(ValueError):
    """A safe intake error suitable for returning from the HTTP API."""


@dataclass(slots=True)
class StudentPdfUpload:
    source_filename: str
    source_pdf_path: Path | None = None
    source_stream: BinaryIO | None = None


class BatchService:
    def __init__(
        self,
        repository: BatchRepository,
        artifact_root: Path | None = None,
        *,
        maximum_upload_mb: int = 50,
        maximum_pdf_pages: int = 100,
    ) -> None:
        self.repository = repository
        self.artifact_root = (
            Path(artifact_root)
            if artifact_root is not None
            else repository.database_path.parent / "artifacts" / "student_batches"
        ).resolve()
        self.maximum_upload_bytes = maximum_upload_mb * 1024 * 1024
        self.maximum_pdf_pages = maximum_pdf_pages

    def register_student_pdfs(
        self, batch_id: str, uploads: list[StudentPdfUpload]
    ) -> list[dict]:
        try:
            batch = self.repository.get_batch(batch_id)
        except BatchNotFoundError as exc:
            raise BatchValidationError("The requested batch does not exist.") from exc
        expected = int(batch["batch_size"])
        if len(uploads) != expected:
            raise BatchValidationError(
                f"Select exactly {expected} labelled student PDFs for this batch."
            )
        if batch["status"] != "collecting":
            raise BatchValidationError("This batch no longer accepts student PDFs.")

        identities = []
        for upload in uploads:
            try:
                identities.append(parse_student_filename(upload.source_filename))
            except StudentFilenameError as exc:
                raise BatchValidationError(str(exc)) from exc
        registrations = [
            identity.normalized_registration_number for identity in identities
        ]
        duplicate = next(
            (
                registration
                for registration in registrations
                if registrations.count(registration) > 1
            ),
            None,
        )
        if duplicate:
            raise BatchValidationError(
                f"Registration number {duplicate} appears more than once in this batch."
            )

        staging_root = self.artifact_root / ".staging" / str(uuid.uuid4())
        final_root = self.artifact_root / "batches" / batch_id
        if final_root.exists():
            raise BatchValidationError("This batch already has stored upload artifacts.")
        records: list[dict] = []
        staging_root.mkdir(parents=True, exist_ok=False)
        try:
            for upload, identity in zip(uploads, identities, strict=True):
                student_id = str(uuid.uuid4())
                submission_id = str(uuid.uuid4())
                staging_student = staging_root / student_id
                final_student = final_root / student_id
                staging_student.mkdir()
                staged_pdf = staging_student / identity.source_filename
                sha256, file_size = self._copy_and_validate(upload, staged_pdf)
                page_count = self._validate_pdf(staged_pdf)

                profile = {
                    "schema_version": "1.0",
                    "student_id": student_id,
                    "student_name": identity.student_name,
                    "registration_number": identity.registration_number,
                    "batch_id": batch_id,
                    "paper_number": batch["paper_number"],
                    "grade_level": batch["grade_level"],
                    "board": batch["board"],
                    "teacher_name": batch["teacher_name"],
                    "class_section": batch["class_section"],
                    "source_filename": identity.source_filename,
                }
                profile_path = staging_student / "profile.json"
                profile_path.write_text(
                    json.dumps(profile, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                records.append(
                    {
                        "student_id": student_id,
                        "submission_id": submission_id,
                        "student_name": identity.student_name,
                        "registration_number": identity.registration_number,
                        "normalized_registration_number": (
                            identity.normalized_registration_number
                        ),
                        "profile": profile,
                        "source_filename": identity.source_filename,
                        "source_pdf_path": (
                            final_student / identity.source_filename
                        ).resolve(),
                        "profile_json_path": (final_student / "profile.json").resolve(),
                        "sha256": sha256,
                        "file_size_bytes": file_size,
                        "page_count": page_count,
                    }
                )

            final_root.parent.mkdir(parents=True, exist_ok=True)
            staging_root.replace(final_root)
            try:
                return self.repository.register_submissions_atomic(batch_id, records)
            except Exception:
                shutil.rmtree(final_root, ignore_errors=True)
                raise
        except BatchValidationError:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise BatchValidationError(
                "The student PDFs could not be stored safely."
            ) from exc

    def _copy_and_validate(
        self, upload: StudentPdfUpload, destination: Path
    ) -> tuple[str, int]:
        digest = hashlib.sha256()
        size = 0
        source: BinaryIO
        should_close = False
        if upload.source_stream is not None:
            source = upload.source_stream
            try:
                source.seek(0)
            except (AttributeError, OSError):
                pass
        elif upload.source_pdf_path is not None:
            source = Path(upload.source_pdf_path).open("rb")
            should_close = True
        else:
            raise BatchValidationError("A student PDF has no readable content.")

        try:
            with destination.open("wb") as output:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > self.maximum_upload_bytes:
                        raise BatchValidationError(
                            "A student PDF exceeds the configured upload limit."
                        )
                    digest.update(chunk)
                    output.write(chunk)
        finally:
            if should_close:
                source.close()

        if size < 5:
            raise BatchValidationError("A student PDF is empty or incomplete.")
        with destination.open("rb") as stored:
            if stored.read(5) != b"%PDF-":
                raise BatchValidationError("A student upload is not a valid PDF file.")
        return digest.hexdigest(), size

    def _validate_pdf(self, path: Path) -> int:
        try:
            with pymupdf.open(path) as document:
                page_count = document.page_count
        except Exception as exc:
            raise BatchValidationError(
                "A student PDF is corrupt or cannot be opened."
            ) from exc
        if page_count < 1:
            raise BatchValidationError("A student PDF contains no pages.")
        if page_count > self.maximum_pdf_pages:
            raise BatchValidationError(
                f"A student PDF exceeds the {self.maximum_pdf_pages}-page limit."
            )
        return page_count
