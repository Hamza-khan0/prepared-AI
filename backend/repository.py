"""SQLite persistence for temporary marking-scheme processing state."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MarkingSchemeRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    id TEXT PRIMARY KEY,
                    paper_number TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS marking_schemes (
                    id TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    source_pdf_path TEXT NOT NULL,
                    page_count INTEGER,
                    raw_ocr_json TEXT,
                    structured_json TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (paper_id) REFERENCES papers(id),
                    UNIQUE (paper_id, version)
                );

                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY,
                    marking_scheme_id TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    page_number INTEGER,
                    file_path TEXT NOT NULL,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (marking_scheme_id) REFERENCES marking_schemes(id)
                );

                CREATE INDEX IF NOT EXISTS idx_schemes_paper_status
                    ON marking_schemes(paper_id, status);
                CREATE INDEX IF NOT EXISTS idx_artifacts_scheme
                    ON artifacts(marking_scheme_id, artifact_type, page_number);
                """
            )

    def create_processing_run(
        self,
        paper_number: str,
        source_filename: str,
        source_pdf_path: Path,
    ) -> str:
        scheme_id = str(uuid.uuid4())
        now = utc_now()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id FROM papers WHERE paper_number = ?", (paper_number,)
            ).fetchone()
            if row is None:
                paper_id = str(uuid.uuid4())
                connection.execute(
                    "INSERT INTO papers (id, paper_number, created_at) VALUES (?, ?, ?)",
                    (paper_id, paper_number, now),
                )
            else:
                paper_id = row["id"]
            version = connection.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 AS version FROM marking_schemes WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()["version"]
            connection.execute(
                """
                INSERT INTO marking_schemes (
                    id, paper_id, version, status, source_filename, source_pdf_path,
                    created_at, updated_at
                ) VALUES (?, ?, ?, 'uploaded', ?, ?, ?, ?)
                """,
                (scheme_id, paper_id, version, source_filename, str(source_pdf_path), now, now),
            )
        return scheme_id

    def set_status(self, scheme_id: str, status: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE marking_schemes SET status = ?, updated_at = ? WHERE id = ?",
                (status, utc_now(), scheme_id),
            )

    def add_artifact(
        self,
        scheme_id: str,
        artifact_type: str,
        file_path: str,
        page_number: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO artifacts (
                    id, marking_scheme_id, artifact_type, page_number,
                    file_path, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    scheme_id,
                    artifact_type,
                    page_number,
                    file_path,
                    json.dumps(metadata) if metadata else None,
                    utc_now(),
                ),
            )

    def complete(
        self,
        scheme_id: str,
        page_count: int,
        raw_ocr: dict[str, Any],
        structured: dict[str, Any],
        status: str = "ready",
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE marking_schemes
                SET status = ?, page_count = ?, raw_ocr_json = ?, structured_json = ?,
                    error_message = NULL, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    page_count,
                    json.dumps(raw_ocr, ensure_ascii=False),
                    json.dumps(structured, ensure_ascii=False),
                    utc_now(),
                    scheme_id,
                ),
            )

    def fail(self, scheme_id: str, message: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE marking_schemes
                SET status = 'failed', error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (message[:1000], utc_now(), scheme_id),
            )

    @staticmethod
    def _deserialize(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["structured_scheme"] = (
            json.loads(result.pop("structured_json")) if result.get("structured_json") else None
        )
        result.pop("raw_ocr_json", None)
        return result

    def get_latest(self, paper_number: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT ms.*, p.paper_number
                FROM marking_schemes ms
                JOIN papers p ON p.id = ms.paper_id
                WHERE p.paper_number = ?
                ORDER BY ms.version DESC
                LIMIT 1
                """,
                (paper_number,),
            ).fetchone()
        return self._deserialize(row) if row else None

    def list_latest(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT ms.*, p.paper_number
                FROM marking_schemes ms
                JOIN papers p ON p.id = ms.paper_id
                JOIN (
                    SELECT paper_id, MAX(version) AS version
                    FROM marking_schemes
                    GROUP BY paper_id
                ) latest ON latest.paper_id = ms.paper_id AND latest.version = ms.version
                ORDER BY ms.created_at DESC
                """
            ).fetchall()
        return [self._deserialize(row) for row in rows]
