"""Durable SQLite state for student intake, processing, and grading."""

from __future__ import annotations

import json
import sqlite3
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Sequence

from .repository import utc_now


def _canonical_scheme_paper_number(
    upload_reference: Any,
    structured_scheme: Any,
) -> str:
    """Prefer the extracted paper identity while retaining upload aliases."""

    if isinstance(structured_scheme, dict):
        candidate = structured_scheme.get("paper_number")
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    if isinstance(upload_reference, str) and upload_reference.strip():
        return upload_reference.strip()
    raise ValueError("The marking scheme has no valid paper number.")


class BatchNotFoundError(LookupError):
    """Raised when a requested batch, submission, or grading job is absent."""


class InvalidStateTransitionError(RuntimeError):
    """Raised when a worker attempts an out-of-order durable transition."""


SUBMISSION_TRANSITIONS: dict[str, set[str]] = {
    "uploaded": {"validating", "failed"},
    "validating": {"converting", "failed"},
    "converting": {"cropping", "ready_for_grading", "failed"},
    "cropping": {"ready_for_grading", "failed"},
    "ready_for_grading": {"grading_queued", "grading", "failed"},
    "grading_queued": {"grading", "failed"},
    "grading": {"validating_result", "failed"},
    "validating_result": {
        "draft_ready",
        "review_queued",
        "needs_review",
        "failed",
    },
    "review_queued": {"reviewing", "needs_review", "failed"},
    "reviewing": {"validating_result", "needs_review", "failed"},
    "needs_review": {"review_queued"},
    "draft_ready": {"reporting", "completed", "failed"},
    "reporting": {"completed", "report_failed"},
    "report_failed": {"reporting"},
    "completed": {"report_failed"},
    "failed": {"validating"},
}

GRADING_JOB_TRANSITIONS: dict[str, set[str]] = {
    "created": {"queued", "preparing", "grading", "failed"},
    "queued": {"preparing", "grading", "failed"},
    "preparing": {"prepared", "failed"},
    "prepared": {"provider_submitted", "grading", "review_requested", "failed"},
    "provider_submitted": {"grading", "review_requested", "failed"},
    "grading": {"validating_result", "review_requested", "failed"},
    "validating_result": {
        "draft_ready",
        "review_requested",
        "needs_review",
        "failed",
    },
    "review_requested": set(),
    "needs_review": set(),
    "draft_ready": set(),
    "failed": {"queued"},
}


class BatchRepository:
    """Small, process-safe repository shared by API and RQ workers."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def initialize(self) -> None:
        """Install the additive Module 2 schema without touching Module 1 data."""

        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS batches (
                    id TEXT PRIMARY KEY,
                    marking_scheme_id TEXT NOT NULL,
                    paper_number TEXT NOT NULL,
                    teacher_name TEXT NOT NULL,
                    exam_board TEXT NOT NULL,
                    grade_level TEXT NOT NULL,
                    class_section TEXT NOT NULL,
                    declared_batch_size INTEGER NOT NULL CHECK (declared_batch_size > 0),
                    status TEXT NOT NULL,
                    prompt_version TEXT,
                    grading_policy_version TEXT,
                    grading_policy_json TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (marking_scheme_id) REFERENCES marking_schemes(id)
                );

                CREATE TABLE IF NOT EXISTS students (
                    id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    student_name TEXT NOT NULL,
                    registration_number TEXT NOT NULL,
                    normalized_registration_number TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (batch_id) REFERENCES batches(id) ON DELETE CASCADE,
                    UNIQUE (batch_id, normalized_registration_number)
                );

                CREATE TABLE IF NOT EXISTS submissions (
                    id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    student_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    source_pdf_path TEXT NOT NULL,
                    profile_json_path TEXT,
                    sha256 TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER,
                    transport_job_id TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (batch_id) REFERENCES batches(id) ON DELETE CASCADE,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS submission_artifacts (
                    id TEXT PRIMARY KEY,
                    submission_id TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    page_number INTEGER,
                    ordinal INTEGER NOT NULL DEFAULT 0,
                    file_path TEXT NOT NULL,
                    sha256 TEXT,
                    bbox_json TEXT,
                    confidence REAL,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (submission_id) REFERENCES submissions(id) ON DELETE CASCADE,
                    UNIQUE (submission_id, artifact_type, page_number, ordinal)
                );

                CREATE TABLE IF NOT EXISTS grading_jobs (
                    id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    submission_id TEXT NOT NULL,
                    marking_scheme_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    route TEXT NOT NULL DEFAULT 'primary',
                    parent_job_id TEXT,
                    reasoning_effort TEXT,
                    policy_version TEXT,
                    escalation_reason_json TEXT,
                    custom_id TEXT NOT NULL UNIQUE,
                    transport_job_id TEXT,
                    provider_batch_id TEXT,
                    request_json_path TEXT,
                    prompt_hash TEXT,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    error_code TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (batch_id) REFERENCES batches(id) ON DELETE CASCADE,
                    FOREIGN KEY (submission_id) REFERENCES submissions(id) ON DELETE CASCADE,
                    FOREIGN KEY (marking_scheme_id) REFERENCES marking_schemes(id),
                    FOREIGN KEY (parent_job_id) REFERENCES grading_jobs(id),
                    UNIQUE (
                        submission_id, marking_scheme_id, prompt_version, model_id
                    )
                );

                CREATE TABLE IF NOT EXISTS grading_attempts (
                    id TEXT PRIMARY KEY,
                    grading_job_id TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    prompt_hash TEXT,
                    provider_batch_id TEXT,
                    provider_request_id TEXT,
                    validation_status TEXT,
                    usage_json TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    FOREIGN KEY (grading_job_id) REFERENCES grading_jobs(id) ON DELETE CASCADE,
                    UNIQUE (grading_job_id, attempt_number)
                );

                CREATE TABLE IF NOT EXISTS grading_results (
                    id TEXT PRIMARY KEY,
                    grading_job_id TEXT NOT NULL UNIQUE,
                    submission_id TEXT NOT NULL UNIQUE,
                    result_json TEXT NOT NULL,
                    awarded_marks REAL,
                    maximum_marks REAL,
                    model_id TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    marking_scheme_id TEXT NOT NULL,
                    selected_candidate_id TEXT,
                    requires_review INTEGER NOT NULL DEFAULT 0,
                    selection_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (grading_job_id) REFERENCES grading_jobs(id) ON DELETE CASCADE,
                    FOREIGN KEY (submission_id) REFERENCES submissions(id) ON DELETE CASCADE,
                    FOREIGN KEY (marking_scheme_id) REFERENCES marking_schemes(id)
                );

                CREATE TABLE IF NOT EXISTS report_artifacts (
                    id TEXT PRIMARY KEY,
                    grading_result_id TEXT NOT NULL UNIQUE,
                    submission_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    pdf_path TEXT,
                    sha256 TEXT,
                    file_size_bytes INTEGER,
                    page_count INTEGER,
                    error_code TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (grading_result_id)
                        REFERENCES grading_results(id) ON DELETE CASCADE,
                    FOREIGN KEY (submission_id)
                        REFERENCES submissions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS grading_candidates (
                    id TEXT PRIMARY KEY,
                    grading_job_id TEXT NOT NULL UNIQUE,
                    submission_id TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    route TEXT NOT NULL,
                    reasoning_effort TEXT,
                    decision_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (grading_job_id) REFERENCES grading_jobs(id) ON DELETE CASCADE,
                    FOREIGN KEY (submission_id) REFERENCES submissions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS provider_batches (
                    id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    prompt_version TEXT,
                    model_id TEXT,
                    route TEXT,
                    reasoning_effort TEXT,
                    request_profile_hash TEXT,
                    run_number INTEGER NOT NULL DEFAULT 1,
                    provider_batch_id TEXT UNIQUE,
                    status TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    input_jsonl_path TEXT NOT NULL,
                    provider_input_file_id TEXT,
                    provider_output_file_id TEXT,
                    provider_error_file_id TEXT,
                    output_jsonl_path TEXT,
                    error_jsonl_path TEXT,
                    usage_json TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (batch_id) REFERENCES batches(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_batches_scheme
                    ON batches(marking_scheme_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_submissions_batch_status
                    ON submissions(batch_id, status);
                CREATE INDEX IF NOT EXISTS idx_submission_artifacts_order
                    ON submission_artifacts(submission_id, page_number, ordinal);
                CREATE INDEX IF NOT EXISTS idx_grading_jobs_batch_status
                    ON grading_jobs(batch_id, status);
                CREATE INDEX IF NOT EXISTS idx_grading_candidates_submission
                    ON grading_candidates(submission_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_report_artifacts_status
                    ON report_artifacts(status, updated_at);
                """
            )
            self._ensure_column(
                connection, "provider_batches", "prompt_version", "TEXT"
            )
            self._ensure_column(connection, "provider_batches", "model_id", "TEXT")
            self._ensure_column(
                connection,
                "provider_batches",
                "run_number",
                "INTEGER NOT NULL DEFAULT 1",
            )
            self._ensure_column(
                connection, "grading_jobs", "prompt_hash", "TEXT"
            )
            self._ensure_column(
                connection,
                "batches",
                "grading_policy_version",
                "TEXT",
            )
            self._ensure_column(
                connection,
                "batches",
                "grading_policy_json",
                "TEXT",
            )
            self._ensure_column(
                connection,
                "grading_jobs",
                "route",
                "TEXT NOT NULL DEFAULT 'primary'",
            )
            self._ensure_column(
                connection, "grading_jobs", "parent_job_id", "TEXT"
            )
            self._ensure_column(
                connection, "grading_jobs", "reasoning_effort", "TEXT"
            )
            self._ensure_column(
                connection, "grading_jobs", "policy_version", "TEXT"
            )
            self._ensure_column(
                connection,
                "grading_jobs",
                "escalation_reason_json",
                "TEXT",
            )
            self._ensure_column(
                connection,
                "grading_results",
                "selected_candidate_id",
                "TEXT",
            )
            self._ensure_column(
                connection,
                "grading_results",
                "requires_review",
                "INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                connection, "grading_results", "selection_json", "TEXT"
            )
            self._ensure_column(
                connection, "provider_batches", "route", "TEXT"
            )
            self._ensure_column(
                connection, "provider_batches", "reasoning_effort", "TEXT"
            )
            self._ensure_column(
                connection,
                "provider_batches",
                "request_profile_hash",
                "TEXT",
            )
            self._ensure_column(
                connection,
                "provider_batches",
                "usage_json",
                "TEXT",
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_grading_jobs_route
                ON grading_jobs(batch_id, model_id, route, status)
                """
            )
            self._ensure_column(
                connection, "grading_attempts", "provider_batch_id", "TEXT"
            )
            provider_index_columns = [
                row["name"]
                for row in connection.execute(
                    "PRAGMA index_info(idx_provider_batch_run)"
                ).fetchall()
            ]
            expected_provider_index = [
                "batch_id",
                "prompt_version",
                "model_id",
                "run_number",
            ]
            if provider_index_columns != expected_provider_index:
                connection.execute("DROP INDEX IF EXISTS idx_provider_batch_run")
                connection.execute(
                    """
                    CREATE UNIQUE INDEX idx_provider_batch_run
                    ON provider_batches(
                        batch_id, prompt_version, model_id, run_number
                    )
                    """
                )

    @staticmethod
    def _ensure_column(
        connection: sqlite3.Connection,
        table: str,
        column: str,
        declaration: str,
    ) -> None:
        columns = {
            row["name"]
            for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            connection.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {declaration}"
            )

    @staticmethod
    def _clean_text(value: str, field: str, maximum: int = 200) -> str:
        cleaned = value.strip()
        if (
            not cleaned
            or len(cleaned) > maximum
            or any(ord(character) < 32 for character in cleaned)
        ):
            raise ValueError(f"{field} is missing or invalid.")
        return cleaned

    def create_batch(
        self,
        *,
        paper_number: str | None,
        marking_scheme_id: str,
        grade_level: str,
        board: str,
        batch_size: int,
        teacher_name: str,
        class_section: str,
        grading_policy: dict[str, Any] | None = None,
    ) -> str:
        if isinstance(batch_size, bool) or not 1 <= int(batch_size) <= 100:
            raise ValueError("Batch size must be between 1 and 100.")
        now = utc_now()
        batch_id = str(uuid.uuid4())
        policy_version: str | None = None
        policy_json: str | None = None
        if grading_policy is not None:
            if not isinstance(grading_policy, dict):
                raise ValueError("grading_policy must be a JSON object.")
            policy_version_value = grading_policy.get("policy_version")
            if (
                not isinstance(policy_version_value, str)
                or not policy_version_value.strip()
            ):
                raise ValueError("grading_policy.policy_version is required.")
            try:
                policy_json = json.dumps(
                    grading_policy,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "grading_policy must contain valid JSON values."
                ) from exc
            policy_version = policy_version_value.strip()
        with self._connect() as connection:
            scheme = connection.execute(
                """
                SELECT ms.id, ms.status, ms.structured_json,
                       p.paper_number AS upload_reference
                FROM marking_schemes ms
                JOIN papers p ON p.id = ms.paper_id
                WHERE ms.id = ?
                """,
                (marking_scheme_id,),
            ).fetchone()
            if scheme is None:
                raise ValueError("The selected marking scheme does not exist.")
            if scheme["status"] != "ready" or not scheme["structured_json"]:
                raise ValueError("The selected marking scheme is not ready for grading.")
            structured_scheme = json.loads(scheme["structured_json"])
            actual_paper_number = _canonical_scheme_paper_number(
                scheme["upload_reference"],
                structured_scheme,
            )
            accepted_paper_numbers = {
                actual_paper_number,
                str(scheme["upload_reference"]).strip(),
            }
            if (
                paper_number is not None
                and paper_number.strip() not in accepted_paper_numbers
            ):
                raise ValueError("The paper number does not match the selected marking scheme.")
            connection.execute(
                """
                INSERT INTO batches (
                    id, marking_scheme_id, paper_number, teacher_name, exam_board,
                    grade_level, class_section, declared_batch_size, status,
                    grading_policy_version, grading_policy_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'collecting', ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    marking_scheme_id,
                    actual_paper_number,
                    self._clean_text(teacher_name, "Teacher name"),
                    self._clean_text(board, "Exam board"),
                    self._clean_text(grade_level, "Grade level"),
                    self._clean_text(class_section, "Class section"),
                    int(batch_size),
                    policy_version,
                    policy_json,
                    now,
                    now,
                ),
            )
        return batch_id

    @staticmethod
    def _batch_from_row(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["batch_size"] = result["declared_batch_size"]
        result["board"] = result["exam_board"]
        raw_policy = result.pop("grading_policy_json", None)
        result["grading_policy"] = (
            json.loads(raw_policy) if raw_policy else None
        )
        return result

    def get_batch(self, batch_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
        if row is None:
            raise BatchNotFoundError("Batch not found.")
        return self._batch_from_row(row)

    def transition_batch(
        self,
        batch_id: str,
        status: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        if status == "failed" and (not error_code or not error_message):
            raise ValueError("Failed batches require a safe error code and message.")
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE batches
                SET status = ?, error_code = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    error_code if status == "failed" else None,
                    error_message[:1000] if error_message else None,
                    utc_now(),
                    batch_id,
                ),
            )
            if cursor.rowcount != 1:
                raise BatchNotFoundError("Batch not found.")
        return self.get_batch(batch_id)

    def set_batch_prompt_version(self, batch_id: str, prompt_version: str) -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE batches
                SET prompt_version = ?, updated_at = ?
                WHERE id = ?
                """,
                (prompt_version, utc_now(), batch_id),
            )
            if cursor.rowcount != 1:
                raise BatchNotFoundError("Batch not found.")

    def refresh_batch_status(self, batch_id: str) -> dict[str, Any]:
        """Derive a safe aggregate status from durable student states."""

        with self._connect() as connection:
            batch = connection.execute(
                "SELECT declared_batch_size FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if batch is None:
                raise BatchNotFoundError("Batch not found.")
            rows = connection.execute(
                "SELECT status FROM submissions WHERE batch_id = ?", (batch_id,)
            ).fetchall()
            statuses = [row["status"] for row in rows]
            if not statuses:
                derived = "collecting"
            elif all(item == "failed" for item in statuses):
                derived = "failed"
            elif all(
                item in {
                    "draft_ready",
                    "completed",
                    "needs_review",
                    "report_failed",
                    "failed",
                }
                for item in statuses
            ):
                derived = (
                    "completed"
                    if all(item in {"draft_ready", "completed"} for item in statuses)
                    else "partial"
                )
            elif any(
                item
                in {
                    "grading_queued",
                    "grading",
                    "validating_result",
                    "review_queued",
                    "reviewing",
                    "reporting",
                }
                for item in statuses
            ):
                derived = "grading"
            elif any(item == "ready_for_grading" for item in statuses):
                derived = "ready_for_grading"
            else:
                derived = "processing"
            error_code = "all_students_failed" if derived == "failed" else None
            error_message = (
                "Every student job failed. Review the individual safe error messages."
                if derived == "failed"
                else None
            )
            connection.execute(
                """
                UPDATE batches
                SET status = ?, error_code = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (derived, error_code, error_message, utc_now(), batch_id),
            )
        return self.get_batch(batch_id)

    def delete_empty_batch(self, batch_id: str) -> bool:
        """Remove only an unsubmitted collecting batch after atomic intake fails."""

        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM batches
                WHERE id = ? AND status = 'collecting'
                  AND NOT EXISTS (
                      SELECT 1 FROM submissions WHERE batch_id = batches.id
                  )
                """,
                (batch_id,),
            )
        return cursor.rowcount == 1

    def register_submissions_atomic(
        self, batch_id: str, records: Iterable[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        prepared = list(records)
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            batch = connection.execute(
                "SELECT * FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if batch is None:
                raise BatchNotFoundError("Batch not found.")
            if batch["status"] != "collecting":
                raise InvalidStateTransitionError("This batch no longer accepts uploads.")
            existing_count = connection.execute(
                "SELECT COUNT(*) AS count FROM submissions WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()["count"]
            if existing_count or len(prepared) != batch["declared_batch_size"]:
                raise ValueError(
                    f"The batch requires exactly {batch['declared_batch_size']} student PDFs."
                )

            for record in prepared:
                connection.execute(
                    """
                    INSERT INTO students (
                        id, batch_id, student_name, registration_number,
                        normalized_registration_number, profile_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["student_id"],
                        batch_id,
                        record["student_name"],
                        record["registration_number"],
                        record["normalized_registration_number"],
                        json.dumps(record["profile"], ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO submissions (
                        id, batch_id, student_id, status, source_filename,
                        source_pdf_path, profile_json_path, sha256,
                        file_size_bytes, page_count, created_at, updated_at
                    ) VALUES (?, ?, ?, 'uploaded', ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["submission_id"],
                        batch_id,
                        record["student_id"],
                        record["source_filename"],
                        str(record["source_pdf_path"]),
                        str(record["profile_json_path"]),
                        record["sha256"],
                        int(record["file_size_bytes"]),
                        record.get("page_count"),
                        now,
                        now,
                    ),
                )
                for ordinal, (artifact_type, artifact_path) in enumerate(
                    (
                        ("source_pdf", record["source_pdf_path"]),
                        ("student_profile", record["profile_json_path"]),
                    ),
                    start=1,
                ):
                    connection.execute(
                        """
                        INSERT INTO submission_artifacts (
                            id, submission_id, artifact_type, ordinal, file_path,
                            sha256, metadata_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(uuid.uuid4()),
                            record["submission_id"],
                            artifact_type,
                            ordinal,
                            str(artifact_path),
                            record["sha256"] if artifact_type == "source_pdf" else None,
                            json.dumps({"question_mapping": "unmapped"}),
                            now,
                        ),
                    )
            connection.execute(
                """
                UPDATE batches
                SET status = 'ready', error_code = NULL, error_message = NULL,
                    updated_at = ?
                WHERE id = ? AND status = 'collecting'
                """,
                (now, batch_id),
            )
        return self.list_submissions(batch_id)

    def add_submission(self, batch_id: str, record: dict[str, Any]) -> str:
        """Compatibility helper; prefer ``register_submissions_atomic``."""

        return self.register_submissions_atomic(batch_id, [record])[0]["id"]

    @staticmethod
    def _submission_from_row(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["profile"] = json.loads(result.pop("profile_json"))
        return result

    def get_submission(self, submission_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT s.*, st.student_name, st.registration_number, st.profile_json
                FROM submissions s
                JOIN students st ON st.id = s.student_id
                WHERE s.id = ?
                """,
                (submission_id,),
            ).fetchone()
        if row is None:
            raise BatchNotFoundError("Submission not found.")
        return self._submission_from_row(row)

    def list_submissions(self, batch_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT s.*, st.student_name, st.registration_number, st.profile_json
                FROM submissions s
                JOIN students st ON st.id = s.student_id
                WHERE s.batch_id = ?
                ORDER BY s.created_at, s.id
                """,
                (batch_id,),
            ).fetchall()
        return [self._submission_from_row(row) for row in rows]

    def transition_submission(
        self,
        submission_id: str,
        status: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        if status not in SUBMISSION_TRANSITIONS:
            raise ValueError("Unknown submission status.")
        if status == "failed" and (not error_code or not error_message):
            raise ValueError("Failed submissions require a safe error code and message.")
        if status != "failed" and (error_code or error_message):
            raise ValueError("Errors may only be recorded with the failed status.")

        unchanged = False
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status FROM submissions WHERE id = ?", (submission_id,)
            ).fetchone()
            if row is None:
                raise BatchNotFoundError("Submission not found.")
            current = row["status"]
            if current == status:
                unchanged = True
            elif status not in SUBMISSION_TRANSITIONS[current]:
                raise InvalidStateTransitionError(
                    f"Submission cannot move from {current} to {status}."
                )
            if not unchanged:
                connection.execute(
                    """
                    UPDATE submissions
                    SET status = ?, error_code = ?, error_message = ?, updated_at = ?
                    WHERE id = ? AND status = ?
                    """,
                    (
                        status,
                        error_code,
                        error_message[:1000] if error_message else None,
                        utc_now(),
                        submission_id,
                        current,
                    ),
                )
        return self.get_submission(submission_id)

    def set_submission_transport_id(
        self, submission_id: str, transport_job_id: str
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE submissions
                SET transport_job_id = ?,
                    status = CASE
                        WHEN status = 'failed' THEN 'uploaded'
                        ELSE status
                    END,
                    error_code = CASE WHEN status = 'failed' THEN NULL ELSE error_code END,
                    error_message = CASE WHEN status = 'failed' THEN NULL ELSE error_message END,
                    updated_at = ?
                WHERE id = ?
                """,
                (transport_job_id, utc_now(), submission_id),
            )

    def replace_submission_artifacts(
        self, submission_id: str, artifacts: list[dict[str, Any]]
    ) -> None:
        """Replace generated page artifacts while retaining source/profile rows."""

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute(
                "SELECT 1 FROM submissions WHERE id = ?", (submission_id,)
            ).fetchone()
            if exists is None:
                raise BatchNotFoundError("Submission not found.")
            connection.execute(
                """
                DELETE FROM submission_artifacts
                WHERE submission_id = ?
                  AND artifact_type NOT IN ('source_pdf', 'student_profile')
                """,
                (submission_id,),
            )
            for artifact in artifacts:
                self._insert_artifact(connection, submission_id, artifact)

    def add_submission_artifact(
        self, submission_id: str, artifact: dict[str, Any]
    ) -> str:
        with self._connect() as connection:
            return self._insert_artifact(connection, submission_id, artifact)

    @staticmethod
    def _insert_artifact(
        connection: sqlite3.Connection,
        submission_id: str,
        artifact: dict[str, Any],
    ) -> str:
        artifact_id = artifact.get("id") or str(uuid.uuid4())
        connection.execute(
            """
            INSERT INTO submission_artifacts (
                id, submission_id, artifact_type, page_number, ordinal,
                file_path, sha256, bbox_json, confidence, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                artifact_id,
                submission_id,
                artifact["artifact_type"],
                artifact.get("page_number"),
                int(artifact.get("ordinal", 0)),
                str(artifact["file_path"]),
                artifact.get("sha256"),
                json.dumps(artifact.get("bbox")) if artifact.get("bbox") is not None else None,
                artifact.get("confidence"),
                json.dumps(artifact.get("metadata"), ensure_ascii=False)
                if artifact.get("metadata") is not None
                else None,
                utc_now(),
            ),
        )
        return artifact_id

    def list_submission_artifacts(
        self, submission_id: str, *, include_internal_paths: bool = True
    ) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM submission_artifacts
                WHERE submission_id = ?
                ORDER BY COALESCE(page_number, 0), ordinal, id
                """,
                (submission_id,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            bbox_json = item.pop("bbox_json")
            metadata_json = item.pop("metadata_json")
            item["bbox"] = json.loads(bbox_json) if bbox_json else None
            item["metadata"] = json.loads(metadata_json) if metadata_json else None
            if not include_internal_paths:
                item.pop("file_path", None)
            results.append(item)
        return results

    def get_marking_scheme(self, marking_scheme_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT ms.id, ms.version, ms.status, ms.structured_json,
                       p.paper_number AS upload_reference
                FROM marking_schemes ms
                JOIN papers p ON p.id = ms.paper_id
                WHERE ms.id = ?
                """,
                (marking_scheme_id,),
            ).fetchone()
        if row is None:
            raise BatchNotFoundError("Marking scheme not found.")
        result = dict(row)
        result["structured_scheme"] = json.loads(result.pop("structured_json"))
        result["paper_number"] = _canonical_scheme_paper_number(
            result["upload_reference"],
            result["structured_scheme"],
        )
        return result

    def create_grading_job(
        self,
        *,
        submission_id: str,
        marking_scheme_id: str,
        prompt_version: str,
        model_id: str,
        route: str = "primary",
        parent_job_id: str | None = None,
        reasoning_effort: str | None = None,
        policy_version: str | None = None,
        escalation_reasons: Sequence[str] | None = None,
    ) -> str:
        if route not in {"primary", "review", "legacy"}:
            raise ValueError("Unknown grading route.")
        if route == "review" and not parent_job_id:
            raise ValueError("Review grading jobs require a parent job.")
        if route != "review" and parent_job_id is not None:
            raise ValueError("Only review grading jobs may have a parent job.")
        if reasoning_effort is not None and reasoning_effort not in {
            "none",
            "low",
            "medium",
            "high",
            "xhigh",
        }:
            raise ValueError("Unknown reasoning effort.")
        reason_json = (
            json.dumps(
                list(escalation_reasons or ()),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if escalation_reasons
            else None
        )
        now = utc_now()
        with self._connect() as connection:
            submission = connection.execute(
                "SELECT batch_id FROM submissions WHERE id = ?", (submission_id,)
            ).fetchone()
            if submission is None:
                raise BatchNotFoundError("Submission not found.")
            existing = connection.execute(
                """
                SELECT id FROM grading_jobs
                WHERE submission_id = ? AND marking_scheme_id = ?
                  AND prompt_version = ? AND model_id = ?
                """,
                (submission_id, marking_scheme_id, prompt_version, model_id),
            ).fetchone()
            if existing is not None:
                existing_job = connection.execute(
                    "SELECT route, parent_job_id FROM grading_jobs WHERE id = ?",
                    (existing["id"],),
                ).fetchone()
                if (
                    existing_job is not None
                    and existing_job["route"] == route
                    and existing_job["parent_job_id"] == parent_job_id
                ):
                    return existing["id"]
                raise ValueError(
                    "A different grading route already uses this model for "
                    "the submission."
                )
            job_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO grading_jobs (
                    id, batch_id, submission_id, marking_scheme_id, status,
                    prompt_version, model_id, route, parent_job_id,
                    reasoning_effort, policy_version, escalation_reason_json,
                    custom_id, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, 'created', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    job_id,
                    submission["batch_id"],
                    submission_id,
                    marking_scheme_id,
                    prompt_version,
                    model_id,
                    route,
                    parent_job_id,
                    reasoning_effort,
                    policy_version,
                    reason_json,
                    f"grading-{job_id}",
                    now,
                    now,
                ),
            )
        return job_id

    @staticmethod
    def _grading_job_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    def get_grading_job(self, grading_job_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM grading_jobs WHERE id = ?", (grading_job_id,)
            ).fetchone()
        if row is None:
            raise BatchNotFoundError("Grading job not found.")
        return self._grading_job_from_row(row)

    def get_grading_job_by_custom_id(self, custom_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM grading_jobs WHERE custom_id = ?", (custom_id,)
            ).fetchone()
        if row is None:
            raise BatchNotFoundError("Grading job not found.")
        return self._grading_job_from_row(row)

    def list_grading_jobs(self, batch_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM grading_jobs
                WHERE batch_id = ?
                ORDER BY created_at, id
                """,
                (batch_id,),
            ).fetchall()
        return [self._grading_job_from_row(row) for row in rows]

    def list_prepared_grading_jobs(
        self,
        batch_id: str,
        model_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if model_id is None:
                rows = connection.execute(
                    """
                    SELECT * FROM grading_jobs
                    WHERE batch_id = ? AND status = 'prepared'
                      AND request_json_path IS NOT NULL
                    ORDER BY created_at, id
                    """,
                    (batch_id,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM grading_jobs
                    WHERE batch_id = ? AND model_id = ?
                      AND status = 'prepared'
                      AND request_json_path IS NOT NULL
                    ORDER BY created_at, id
                    """,
                    (batch_id, model_id),
                ).fetchall()
        return [self._grading_job_from_row(row) for row in rows]

    def grading_batch_is_ready_for_provider(
        self,
        batch_id: str,
        model_id: str | None = None,
    ) -> bool:
        """Return true once every student is prepared or safely isolated as failed."""

        with self._connect() as connection:
            batch = connection.execute(
                "SELECT declared_batch_size FROM batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if batch is None:
                raise BatchNotFoundError("Batch not found.")
            if model_id is not None:
                row = connection.execute(
                    """
                    SELECT
                        COUNT(*) AS total,
                        SUM(CASE WHEN route = 'review' THEN 1 ELSE 0 END)
                            AS review_total,
                        SUM(
                            CASE WHEN status IN (
                                'prepared', 'provider_submitted', 'grading',
                                'validating_result', 'draft_ready',
                                'review_requested', 'needs_review', 'failed'
                            ) THEN 1 ELSE 0 END
                        ) AS terminal
                    FROM grading_jobs
                    WHERE batch_id = ? AND model_id = ?
                    """,
                    (batch_id, model_id),
                ).fetchone()
                return (
                    row["total"] > 0
                    and row["terminal"] == row["total"]
                    and (
                        row["review_total"] > 0
                        or row["total"] == batch["declared_batch_size"]
                    )
                )
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(
                        CASE WHEN s.status = 'failed' OR EXISTS (
                            SELECT 1
                            FROM grading_jobs gj
                            WHERE gj.submission_id = s.id
                              AND gj.status IN (
                                  'prepared', 'provider_submitted', 'grading',
                                  'validating_result', 'draft_ready',
                                  'review_requested', 'needs_review', 'failed'
                              )
                        ) THEN 1 ELSE 0 END
                    ) AS terminal
                FROM submissions s
                WHERE s.batch_id = ?
                """,
                (batch_id,),
            ).fetchone()
        return (
            row["total"] == batch["declared_batch_size"]
            and row["terminal"] == batch["declared_batch_size"]
            and row["total"] > 0
        )

    def grading_model_is_ready_for_provider(
        self,
        batch_id: str,
        model_id: str,
    ) -> bool:
        return self.grading_batch_is_ready_for_provider(
            batch_id,
            model_id=model_id,
        )

    def find_grading_job(
        self,
        *,
        submission_id: str,
        marking_scheme_id: str,
        prompt_version: str,
        model_id: str,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM grading_jobs
                WHERE submission_id = ? AND marking_scheme_id = ?
                  AND prompt_version = ? AND model_id = ?
                """,
                (submission_id, marking_scheme_id, prompt_version, model_id),
            ).fetchone()
        return self._grading_job_from_row(row) if row else None

    def set_grading_job_transport_id(
        self, grading_job_id: str, transport_job_id: str
    ) -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE grading_jobs
                SET status = 'queued', transport_job_id = ?, error_code = NULL,
                    error_message = NULL, updated_at = ?
                WHERE id = ? AND status IN ('created', 'failed')
                """,
                (transport_job_id, utc_now(), grading_job_id),
            )
            if cursor.rowcount != 1:
                row = connection.execute(
                    "SELECT status FROM grading_jobs WHERE id = ?", (grading_job_id,)
                ).fetchone()
                if row is None:
                    raise BatchNotFoundError("Grading job not found.")
                if row["status"] != "queued":
                    raise InvalidStateTransitionError("Grading job could not be queued.")

    def set_grading_job_request(
        self,
        grading_job_id: str,
        request_json_path: str,
        *,
        prompt_hash: str | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE grading_jobs
                SET request_json_path = ?, prompt_hash = ?, updated_at = ?
                WHERE id = ?
                """,
                (request_json_path, prompt_hash, utc_now(), grading_job_id),
            )

    def record_grading_attempt(
        self,
        grading_job_id: str,
        *,
        validation_status: str,
        provider_request_id: str | None = None,
        usage: dict[str, Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> str:
        """Persist one provider/validation attempt without storing prompt content."""

        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            job = connection.execute(
                "SELECT * FROM grading_jobs WHERE id = ?", (grading_job_id,)
            ).fetchone()
            if job is None:
                raise BatchNotFoundError("Grading job not found.")
            next_attempt = connection.execute(
                """
                SELECT COALESCE(MAX(attempt_number), 0) + 1 AS next_attempt
                FROM grading_attempts
                WHERE grading_job_id = ?
                """,
                (grading_job_id,),
            ).fetchone()["next_attempt"]
            attempt_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO grading_attempts (
                    id, grading_job_id, attempt_number, model_id,
                    prompt_version, prompt_hash, provider_batch_id,
                    provider_request_id,
                    validation_status, usage_json, error_code, error_message,
                    created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    grading_job_id,
                    next_attempt,
                    job["model_id"],
                    job["prompt_version"],
                    job["prompt_hash"],
                    job["provider_batch_id"],
                    provider_request_id,
                    validation_status,
                    json.dumps(usage, ensure_ascii=False) if usage else None,
                    error_code,
                    error_message[:1000] if error_message else None,
                    now,
                    now,
                ),
            )
        return attempt_id

    def list_grading_attempts(self, grading_job_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM grading_attempts
                WHERE grading_job_id = ?
                ORDER BY attempt_number
                """,
                (grading_job_id,),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            usage_json = item.pop("usage_json")
            item["usage"] = json.loads(usage_json) if usage_json else None
            results.append(item)
        return results

    def list_grading_attempts_for_batch(
        self,
        batch_id: str,
    ) -> list[dict[str, Any]]:
        """Return usage-only attempt records for one batch cost calculation."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT ga.model_id, ga.provider_batch_id, ga.usage_json,
                       ga.validation_status, ga.created_at
                FROM grading_attempts AS ga
                JOIN grading_jobs AS gj ON gj.id = ga.grading_job_id
                WHERE gj.batch_id = ?
                ORDER BY ga.created_at, ga.id
                """,
                (batch_id,),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            raw_usage = item.pop("usage_json")
            item["usage"] = (
                json.loads(raw_usage)
                if isinstance(raw_usage, str) and raw_usage
                else None
            )
            results.append(item)
        return results

    def set_grading_job_provider_batch(
        self, grading_job_id: str, provider_batch_id: str
    ) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                """
                UPDATE grading_jobs
                SET provider_batch_id = ?, status = 'provider_submitted', updated_at = ?
                WHERE id = ?
                """,
                (provider_batch_id, utc_now(), grading_job_id),
            )
            if cursor.rowcount != 1:
                raise BatchNotFoundError("Grading job not found.")
            connection.execute(
                """
                UPDATE submissions
                SET status = 'grading', error_code = NULL,
                    error_message = NULL, updated_at = ?
                WHERE id = (
                    SELECT submission_id FROM grading_jobs WHERE id = ?
                ) AND status = 'grading_queued'
                """,
                (utc_now(), grading_job_id),
            )

    def list_grading_jobs_for_provider(
        self, provider_batch_id: str
    ) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM grading_jobs
                WHERE provider_batch_id = ?
                ORDER BY created_at, id
                """,
                (provider_batch_id,),
            ).fetchall()
        return [self._grading_job_from_row(row) for row in rows]

    def transition_grading_job(
        self,
        grading_job_id: str,
        status: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        if status not in GRADING_JOB_TRANSITIONS:
            raise ValueError("Unknown grading job status.")
        if status == "failed" and (not error_code or not error_message):
            raise ValueError("Failed grading jobs require a safe error code and message.")
        unchanged = False
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status FROM grading_jobs WHERE id = ?", (grading_job_id,)
            ).fetchone()
            if row is None:
                raise BatchNotFoundError("Grading job not found.")
            current = row["status"]
            if current == status:
                unchanged = True
            elif status not in GRADING_JOB_TRANSITIONS[current]:
                raise InvalidStateTransitionError(
                    f"Grading job cannot move from {current} to {status}."
                )
            if not unchanged:
                connection.execute(
                    """
                    UPDATE grading_jobs
                    SET status = ?, error_code = ?, error_message = ?,
                        attempt_count = attempt_count + ?,
                        updated_at = ?
                    WHERE id = ? AND status = ?
                    """,
                    (
                        status,
                        error_code if status == "failed" else None,
                        error_message[:1000] if error_message else None,
                        1 if status == "grading" else 0,
                        utc_now(),
                        grading_job_id,
                        current,
                    ),
                )
        return self.get_grading_job(grading_job_id)

    def save_grading_candidate(
        self,
        grading_job_id: str,
        result: dict[str, Any],
        *,
        decision: dict[str, Any],
    ) -> str:
        """Persist one validated model candidate without selecting it as final."""

        payload_json = json.dumps(
            deepcopy(result),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        decision_json = json.dumps(
            deepcopy(decision),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            job = connection.execute(
                "SELECT * FROM grading_jobs WHERE id = ?",
                (grading_job_id,),
            ).fetchone()
            if job is None:
                raise BatchNotFoundError("Grading job not found.")
            if job["status"] not in {
                "validating_result",
                "draft_ready",
                "review_requested",
            }:
                raise InvalidStateTransitionError(
                    "A candidate may only be saved after validation starts."
                )
            existing = connection.execute(
                """
                SELECT id, result_json, decision_json
                FROM grading_candidates
                WHERE grading_job_id = ?
                """,
                (grading_job_id,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["result_json"] != payload_json
                    or existing["decision_json"] != decision_json
                ):
                    raise InvalidStateTransitionError(
                        "A different candidate is already stored for this job."
                    )
                return str(existing["id"])
            candidate_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO grading_candidates (
                    id, grading_job_id, submission_id, result_json, model_id,
                    prompt_version, route, reasoning_effort, decision_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_id,
                    grading_job_id,
                    job["submission_id"],
                    payload_json,
                    job["model_id"],
                    job["prompt_version"],
                    job["route"],
                    job["reasoning_effort"],
                    decision_json,
                    now,
                    now,
                ),
            )
        return candidate_id

    def get_grading_candidate_for_job(
        self,
        grading_job_id: str,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM grading_candidates
                WHERE grading_job_id = ?
                """,
                (grading_job_id,),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["result"] = json.loads(result.pop("result_json"))
        result["decision"] = json.loads(result.pop("decision_json"))
        return result

    def request_grading_review(
        self,
        primary_job_id: str,
        *,
        model_id: str,
        reasoning_effort: str,
        policy_version: str,
        reasons: Sequence[str],
    ) -> str:
        """Atomically retain Terra state and create exactly one Sol child."""

        if not reasons:
            raise ValueError("At least one escalation reason is required.")
        reason_json = json.dumps(
            list(reasons),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            primary = connection.execute(
                "SELECT * FROM grading_jobs WHERE id = ?",
                (primary_job_id,),
            ).fetchone()
            if primary is None:
                raise BatchNotFoundError("Primary grading job not found.")
            if primary["route"] not in {"primary", "legacy"}:
                raise InvalidStateTransitionError(
                    "Only a primary grading job can request review."
                )
            final = connection.execute(
                "SELECT id FROM grading_results WHERE submission_id = ?",
                (primary["submission_id"],),
            ).fetchone()
            if final is not None:
                raise InvalidStateTransitionError(
                    "A final report already exists for this submission."
                )
            existing = connection.execute(
                """
                SELECT id FROM grading_jobs
                WHERE submission_id = ? AND marking_scheme_id = ?
                  AND prompt_version = ? AND model_id = ?
                """,
                (
                    primary["submission_id"],
                    primary["marking_scheme_id"],
                    primary["prompt_version"],
                    model_id,
                ),
            ).fetchone()
            if existing is None:
                review_job_id = str(uuid.uuid4())
                connection.execute(
                    """
                    INSERT INTO grading_jobs (
                        id, batch_id, submission_id, marking_scheme_id, status,
                        prompt_version, model_id, route, parent_job_id,
                        reasoning_effort, policy_version,
                        escalation_reason_json, custom_id, created_at, updated_at
                    ) VALUES (
                        ?, ?, ?, ?, 'created', ?, ?, 'review', ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        review_job_id,
                        primary["batch_id"],
                        primary["submission_id"],
                        primary["marking_scheme_id"],
                        primary["prompt_version"],
                        model_id,
                        primary_job_id,
                        reasoning_effort,
                        policy_version,
                        reason_json,
                        f"grading-{review_job_id}",
                        now,
                        now,
                    ),
                )
            else:
                review_job_id = str(existing["id"])

            if primary["status"] != "review_requested":
                if "review_requested" not in GRADING_JOB_TRANSITIONS.get(
                    str(primary["status"]),
                    set(),
                ):
                    raise InvalidStateTransitionError(
                        "Primary grading job cannot enter review."
                    )
                connection.execute(
                    """
                    UPDATE grading_jobs
                    SET status = 'review_requested',
                        escalation_reason_json = ?, error_code = NULL,
                        error_message = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (reason_json, now, primary_job_id),
                )
            submission = connection.execute(
                "SELECT status FROM submissions WHERE id = ?",
                (primary["submission_id"],),
            ).fetchone()
            if submission is None:
                raise BatchNotFoundError("Submission not found.")
            if submission["status"] != "review_queued":
                if submission["status"] not in {
                    "grading",
                    "validating_result",
                    "ready_for_grading",
                    "grading_queued",
                }:
                    raise InvalidStateTransitionError(
                        "Submission cannot enter model review."
                    )
                connection.execute(
                    """
                    UPDATE submissions
                    SET status = 'review_queued', error_code = NULL,
                        error_message = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (now, primary["submission_id"]),
                )
        return review_job_id

    def finalize_grading_candidate(
        self,
        grading_job_id: str,
        candidate_id: str,
        *,
        requires_review: bool = False,
        selection: dict[str, Any] | None = None,
    ) -> str:
        """Atomically select one immutable validated candidate and finish states."""

        if not isinstance(requires_review, bool):
            raise ValueError("requires_review must be a boolean.")
        selection_json = json.dumps(
            selection or {"decision": "selected"},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            job = connection.execute(
                "SELECT * FROM grading_jobs WHERE id = ?",
                (grading_job_id,),
            ).fetchone()
            if job is None:
                raise BatchNotFoundError("Grading job not found.")
            candidate = connection.execute(
                """
                SELECT * FROM grading_candidates
                WHERE id = ? AND grading_job_id = ?
                """,
                (candidate_id, grading_job_id),
            ).fetchone()
            if candidate is None:
                raise BatchNotFoundError("Grading candidate not found.")
            existing = connection.execute(
                "SELECT * FROM grading_results WHERE submission_id = ?",
                (job["submission_id"],),
            ).fetchone()
            if existing is not None:
                if (
                    existing["grading_job_id"] == grading_job_id
                    and existing["selected_candidate_id"] == candidate_id
                ):
                    return str(existing["id"])
                raise InvalidStateTransitionError(
                    "An immutable final report already exists for this submission."
                )
            if job["status"] != "validating_result":
                raise InvalidStateTransitionError(
                    "A final report may only be selected after validation."
                )
            payload = json.loads(candidate["result_json"])
            summary = payload.get("summary") or {}
            result_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO grading_results (
                    id, grading_job_id, submission_id, result_json, awarded_marks,
                    maximum_marks, model_id, prompt_version, marking_scheme_id,
                    selected_candidate_id, requires_review, selection_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result_id,
                    grading_job_id,
                    job["submission_id"],
                    candidate["result_json"],
                    summary.get("awarded_marks"),
                    summary.get("maximum_marks"),
                    job["model_id"],
                    job["prompt_version"],
                    job["marking_scheme_id"],
                    candidate_id,
                    int(requires_review),
                    selection_json,
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                UPDATE grading_jobs
                SET status = 'draft_ready', error_code = NULL,
                    error_message = NULL, updated_at = ?
                WHERE id = ?
                """,
                (now, grading_job_id),
            )
            connection.execute(
                """
                UPDATE submissions
                SET status = ?, error_code = NULL,
                    error_message = NULL, updated_at = ?
                WHERE id = ?
                """,
                (
                    "needs_review" if requires_review else "draft_ready",
                    now,
                    job["submission_id"],
                ),
            )
        return result_id

    def mark_grading_needs_review(
        self,
        grading_job_id: str,
        *,
        error_code: str,
        error_message: str,
    ) -> None:
        """Terminate an exhausted review without fabricating a report."""

        if not error_code or not error_message:
            raise ValueError("A safe review error code and message are required.")
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            job = connection.execute(
                "SELECT * FROM grading_jobs WHERE id = ?",
                (grading_job_id,),
            ).fetchone()
            if job is None:
                raise BatchNotFoundError("Grading job not found.")
            if job["status"] not in {
                "created",
                "queued",
                "preparing",
                "prepared",
                "provider_submitted",
                "grading",
                "validating_result",
                "failed",
            }:
                if job["status"] == "needs_review":
                    return
                raise InvalidStateTransitionError(
                    "The grading job cannot enter manual review."
                )
            connection.execute(
                """
                UPDATE grading_jobs
                SET status = 'needs_review', error_code = ?, error_message = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    error_code,
                    error_message[:1000],
                    now,
                    grading_job_id,
                ),
            )
            connection.execute(
                """
                UPDATE submissions
                SET status = 'needs_review', error_code = ?, error_message = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    error_code,
                    error_message[:1000],
                    now,
                    job["submission_id"],
                ),
            )

    def save_grading_result(
        self, grading_job_id: str, result: dict[str, Any]
    ) -> str:
        candidate_id = self.save_grading_candidate(
            grading_job_id,
            result,
            decision={"required": False, "reasons": [], "legacy_api": True},
        )
        return self.finalize_grading_candidate(
            grading_job_id,
            candidate_id,
            selection={"decision": "selected", "legacy_api": True},
        )

    def get_grading_result(self, result_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM grading_results WHERE id = ?", (result_id,)
            ).fetchone()
        if row is None:
            raise BatchNotFoundError("Grading result not found.")
        result = dict(row)
        result["result"] = json.loads(result.pop("result_json"))
        raw_selection = result.pop("selection_json", None)
        result["selection"] = (
            json.loads(raw_selection) if raw_selection else None
        )
        result["requires_review"] = bool(result.get("requires_review"))
        return result

    def get_grading_result_for_submission(
        self, submission_id: str
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM grading_results WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["result"] = json.loads(result.pop("result_json"))
        raw_selection = result.pop("selection_json", None)
        result["selection"] = (
            json.loads(raw_selection) if raw_selection else None
        )
        result["requires_review"] = bool(result.get("requires_review"))
        return result

    def claim_report_artifact(self, grading_result_id: str) -> str:
        """Create or safely reclaim one idempotent PDF-generation record."""

        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            result = connection.execute(
                """
                SELECT gr.id, gr.submission_id, gr.requires_review, s.status
                FROM grading_results AS gr
                JOIN submissions AS s ON s.id = gr.submission_id
                WHERE gr.id = ?
                """,
                (grading_result_id,),
            ).fetchone()
            if result is None:
                raise BatchNotFoundError("Grading result not found.")
            existing = connection.execute(
                """
                SELECT * FROM report_artifacts
                WHERE grading_result_id = ?
                """,
                (grading_result_id,),
            ).fetchone()
            if existing is None:
                report_id = str(uuid.uuid4())
                connection.execute(
                    """
                    INSERT INTO report_artifacts (
                        id, grading_result_id, submission_id, status,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, 'generating', ?, ?)
                    """,
                    (
                        report_id,
                        grading_result_id,
                        result["submission_id"],
                        now,
                        now,
                    ),
                )
            else:
                report_id = str(existing["id"])
                if existing["status"] == "failed":
                    connection.execute(
                        """
                        UPDATE report_artifacts
                        SET status = 'generating', pdf_path = NULL,
                            sha256 = NULL, file_size_bytes = NULL,
                            page_count = NULL, error_code = NULL,
                            error_message = NULL, updated_at = ?
                        WHERE id = ?
                        """,
                        (now, report_id),
                    )
            if not bool(result["requires_review"]) and result["status"] in {
                "draft_ready",
                "report_failed",
            }:
                connection.execute(
                    """
                    UPDATE submissions
                    SET status = 'reporting', error_code = NULL,
                        error_message = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (now, result["submission_id"]),
                )
        return report_id

    def mark_report_ready(
        self,
        report_id: str,
        *,
        pdf_path: str,
        sha256: str,
        file_size_bytes: int,
        page_count: int,
    ) -> None:
        """Finalize one verified PDF and complete an approved submission."""

        if (
            not pdf_path
            or len(sha256) != 64
            or file_size_bytes <= 0
            or page_count <= 0
        ):
            raise ValueError("Verified report metadata is invalid.")
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT ra.status, ra.submission_id, gr.requires_review
                FROM report_artifacts AS ra
                JOIN grading_results AS gr ON gr.id = ra.grading_result_id
                WHERE ra.id = ?
                """,
                (report_id,),
            ).fetchone()
            if row is None:
                raise BatchNotFoundError("Report artifact not found.")
            if row["status"] == "ready":
                return
            if row["status"] != "generating":
                raise InvalidStateTransitionError(
                    "The report artifact is not being generated."
                )
            connection.execute(
                """
                UPDATE report_artifacts
                SET status = 'ready', pdf_path = ?, sha256 = ?,
                    file_size_bytes = ?, page_count = ?,
                    error_code = NULL, error_message = NULL, updated_at = ?
                WHERE id = ?
                """,
                (
                    pdf_path,
                    sha256,
                    int(file_size_bytes),
                    int(page_count),
                    now,
                    report_id,
                ),
            )
            if not bool(row["requires_review"]):
                connection.execute(
                    """
                    UPDATE submissions
                    SET status = 'completed', error_code = NULL,
                        error_message = NULL, updated_at = ?
                    WHERE id = ? AND status IN ('draft_ready', 'reporting')
                    """,
                    (now, row["submission_id"]),
                )

    def mark_report_failed(
        self,
        report_id: str,
        *,
        error_code: str,
        error_message: str,
    ) -> None:
        """Persist a content-free report failure without losing grading JSON."""

        if not error_code or not error_message:
            raise ValueError("A safe report failure is required.")
        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT ra.submission_id, gr.requires_review
                FROM report_artifacts AS ra
                JOIN grading_results AS gr ON gr.id = ra.grading_result_id
                WHERE ra.id = ?
                """,
                (report_id,),
            ).fetchone()
            if row is None:
                raise BatchNotFoundError("Report artifact not found.")
            connection.execute(
                """
                UPDATE report_artifacts
                SET status = 'failed', pdf_path = NULL, sha256 = NULL,
                    file_size_bytes = NULL, page_count = NULL,
                    error_code = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    error_code[:100],
                    error_message[:1000],
                    now,
                    report_id,
                ),
            )
            if not bool(row["requires_review"]):
                connection.execute(
                    """
                    UPDATE submissions
                    SET status = 'report_failed', error_code = ?,
                        error_message = ?, updated_at = ?
                    WHERE id = ?
                      AND status IN ('draft_ready', 'reporting', 'completed')
                    """,
                    (
                        error_code[:100],
                        error_message[:1000],
                        now,
                        row["submission_id"],
                    ),
                )

    def get_report_artifact(self, report_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT ra.*, gr.requires_review, gr.model_id,
                       b.paper_number, st.student_name,
                       st.registration_number
                FROM report_artifacts AS ra
                JOIN grading_results AS gr ON gr.id = ra.grading_result_id
                JOIN submissions AS s ON s.id = ra.submission_id
                JOIN students AS st ON st.id = s.student_id
                JOIN batches AS b ON b.id = s.batch_id
                WHERE ra.id = ?
                """,
                (report_id,),
            ).fetchone()
        if row is None:
            raise BatchNotFoundError("Report artifact not found.")
        item = dict(row)
        item["requires_review"] = bool(item["requires_review"])
        return item

    def get_report_for_submission(
        self,
        submission_id: str,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT ra.id
                FROM report_artifacts AS ra
                WHERE ra.submission_id = ?
                """,
                (submission_id,),
            ).fetchone()
        return self.get_report_artifact(str(row["id"])) if row else None

    def create_provider_batch(
        self,
        batch_id: str,
        input_jsonl_path: str,
        endpoint: str = "/v1/responses",
        *,
        prompt_version: str | None = None,
        model_id: str | None = None,
        route: str | None = None,
        reasoning_effort: str | None = None,
        request_profile_hash: str | None = None,
    ) -> str:
        record_id = str(uuid.uuid4())
        now = utc_now()
        with self._connect() as connection:
            run_number = connection.execute(
                """
                SELECT COALESCE(MAX(run_number), 0) + 1 AS next_run
                FROM provider_batches
                WHERE batch_id = ? AND prompt_version IS ?
                  AND model_id IS ?
                """,
                (batch_id, prompt_version, model_id),
            ).fetchone()["next_run"]
            connection.execute(
                """
                INSERT INTO provider_batches (
                    id, batch_id, prompt_version, model_id, route,
                    reasoning_effort, request_profile_hash,
                    run_number, status,
                    endpoint, input_jsonl_path,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'prepared', ?, ?, ?, ?)
                """,
                (
                    record_id,
                    batch_id,
                    prompt_version,
                    model_id,
                    route,
                    reasoning_effort,
                    request_profile_hash,
                    run_number,
                    endpoint,
                    input_jsonl_path,
                    now,
                    now,
                ),
            )
        return record_id

    def claim_provider_batch(
        self,
        batch_id: str,
        input_jsonl_path: str,
        prompt_version: str,
        model_id: str,
        *,
        route: str | None = None,
        reasoning_effort: str | None = None,
        request_profile_hash: str | None = None,
    ) -> str | None:
        """Atomically claim one provider submission for a grading run.

        A failed or interrupted local pre-submission reuses the same durable
        record and idempotency identity. A later retry after a terminal remote
        run receives the next run number.
        """

        now = utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT * FROM provider_batches
                WHERE batch_id = ? AND prompt_version = ? AND model_id = ?
                ORDER BY run_number DESC
                LIMIT 1
                """,
                (batch_id, prompt_version, model_id),
            ).fetchone()
            if existing is not None:
                if (
                    existing["status"] == "failed"
                    and not existing["provider_batch_id"]
                ):
                    connection.execute(
                        """
                        UPDATE provider_batches
                        SET status = 'prepared', input_jsonl_path = ?,
                            error_code = NULL, error_message = NULL, updated_at = ?
                        WHERE id = ?
                        """,
                        (input_jsonl_path, now, existing["id"]),
                    )
                    return str(existing["id"])
                if existing["status"] not in {
                    "completed",
                    "failed",
                    "expired",
                    "cancelled",
                    "results_imported",
                }:
                    if not existing["provider_batch_id"]:
                        return str(existing["id"])
                    return None
                run_number = int(existing["run_number"]) + 1
            else:
                run_number = 1

            record_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO provider_batches (
                    id, batch_id, prompt_version, model_id, route,
                    reasoning_effort, request_profile_hash, run_number,
                    status, endpoint,
                    input_jsonl_path, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, 'prepared',
                    '/v1/responses', ?, ?, ?
                )
                """,
                (
                    record_id,
                    batch_id,
                    prompt_version,
                    model_id,
                    route,
                    reasoning_effort,
                    request_profile_hash,
                    run_number,
                    input_jsonl_path,
                    now,
                    now,
                ),
            )
        return record_id

    def update_provider_batch(
        self, record_id: str, **values: Any
    ) -> None:
        allowed = {
            "provider_batch_id",
            "status",
            "provider_input_file_id",
            "provider_output_file_id",
            "provider_error_file_id",
            "output_jsonl_path",
            "error_jsonl_path",
            "usage_json",
            "error_code",
            "error_message",
        }
        updates = {key: value for key, value in values.items() if key in allowed}
        if "usage_json" in updates and isinstance(updates["usage_json"], dict):
            updates["usage_json"] = json.dumps(
                updates["usage_json"],
                ensure_ascii=False,
                separators=(",", ":"),
            )
        if not updates:
            return
        assignments = ", ".join(f"{key} = ?" for key in updates)
        with self._connect() as connection:
            connection.execute(
                f"UPDATE provider_batches SET {assignments}, updated_at = ? WHERE id = ?",
                (*updates.values(), utc_now(), record_id),
            )

    def get_provider_batch(self, record_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM provider_batches WHERE id = ?", (record_id,)
            ).fetchone()
        if row is None:
            raise BatchNotFoundError("Provider batch not found.")
        return self._provider_batch_from_row(row)

    def get_provider_batch_for_batch(
        self,
        batch_id: str,
        prompt_version: str,
        model_id: str,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM provider_batches
                WHERE batch_id = ? AND prompt_version = ? AND model_id = ?
                ORDER BY run_number DESC
                LIMIT 1
                """,
                (batch_id, prompt_version, model_id),
            ).fetchone()
        return self._provider_batch_from_row(row) if row else None

    def get_provider_batch_by_provider_id(
        self, provider_batch_id: str
    ) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM provider_batches
                WHERE provider_batch_id = ?
                """,
                (provider_batch_id,),
            ).fetchone()
        if row is None:
            raise BatchNotFoundError("Provider batch not found.")
        return self._provider_batch_from_row(row)

    def list_provider_batches(self, batch_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM provider_batches
                WHERE batch_id = ?
                ORDER BY created_at, id
                """,
                (batch_id,),
            ).fetchall()
        return [self._provider_batch_from_row(row) for row in rows]

    @staticmethod
    def _provider_batch_from_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        raw_usage = item.pop("usage_json", None)
        if isinstance(raw_usage, str) and raw_usage:
            try:
                parsed = json.loads(raw_usage)
            except json.JSONDecodeError:
                parsed = None
            item["usage"] = parsed if isinstance(parsed, dict) else None
        else:
            item["usage"] = None
        return item
