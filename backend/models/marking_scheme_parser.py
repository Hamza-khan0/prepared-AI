"""Build a validated marking-scheme graph from layout-aware document data."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any


TOTAL_PATTERN = re.compile(
    r"Total\s+for\s+Question\s+(?P<number>\d+)\s*=\s*(?P<marks>\d+)\s*marks?",
    re.IGNORECASE,
)
QUESTION_PATTERN = re.compile(
    r"^(?:(?:question|ques(?:tion)?|q)\s*)?"
    r"(?P<number>[1-9]\d*(?:\s*(?:\([a-z0-9ivx]+\)|\.[a-z0-9]+|[a-z]\)))*)"
    r"(?:\s*[:.\-]\s*|\s+)(?P<body>.+)$",
    re.IGNORECASE,
)
PART_PATTERN = re.compile(r"^(?:\([a-z]\)|\([ivxlcdm]+\))(?:\s+(?:\([ivxlcdm]+\)))?$", re.IGNORECASE)
MARK_PATTERNS = (
    re.compile(r"\[(?P<marks>\d+)\]\s*$", re.IGNORECASE),
    re.compile(r"\((?P<marks>\d+)\s*marks?\)\s*$", re.IGNORECASE),
    re.compile(r"\b(?P<marks>\d+)\s*marks?\s*$", re.IGNORECASE),
)
MARK_CODE_PATTERN = re.compile(r"\b[MABP](?P<marks>\d+)\b", re.IGNORECASE)
TOP_LEVEL_REFERENCE_PATTERN = re.compile(r"^(?P<number>[1-9]\d*)\b")


class MarkingSchemeParser:
    schema_version = "2.0"

    @staticmethod
    def _normalise_whitespace(value: str | None) -> str:
        return re.sub(r"\s+", " ", value or "").strip()

    @staticmethod
    def _question_id(number: str) -> str:
        safe = re.sub(r"[^a-z0-9]+", "-", number.lower()).strip("-")
        return f"q-{safe}"

    @staticmethod
    def _parent_number(number: str) -> str | None:
        parenthesized = re.search(r"\([^)]+\)$", number)
        if parenthesized:
            return number[: parenthesized.start()] or None
        if "." in number:
            return number.rsplit(".", 1)[0]
        return None

    @staticmethod
    def _extract_marks(text: str) -> tuple[str, int | None]:
        for pattern in MARK_PATTERNS:
            match = pattern.search(text)
            if match:
                return text[: match.start()].strip(" -:;"), int(match.group("marks"))
        codes = MARK_CODE_PATTERN.findall(text)
        if codes:
            return text, sum(int(value) for value in codes)
        return text, None

    def _metadata(self, pages: list[dict[str, Any]]) -> dict[str, Any]:
        front_text = "\n".join(page.get("text", "") for page in pages[:3])
        compact = self._normalise_whitespace(front_text)

        board = "Pearson Edexcel" if re.search(r"Pearson\s+Edexcel", compact, re.I) else None
        qualification_match = re.search(
            r"Pearson\s+Edexcel\s+(.+?)\s+In\s+", compact, re.I
        )
        subject_match = re.search(
            r"\bIn\s+(.+?)\s*\((?P<code>[A-Z0-9]+)\)\s*Paper\s+(?P<paper>[A-Z0-9]+)",
            compact,
            re.I,
        )
        series_match = re.search(
            r"\b(Spring|Summer|Autumn|Winter|January|June|November)\s+(20\d{2})\b",
            compact,
            re.I,
        )
        publication_match = re.search(r"Publications?\s+Code\s+([A-Z0-9_\-/]+)", compact, re.I)
        log_match = re.search(r"Question\s+Paper\s+Log\s+Number\s+([A-Z0-9_\-/]+)", compact, re.I)

        paper_component = subject_match.group("paper").upper() if subject_match else None
        specification_code = subject_match.group("code").upper() if subject_match else None
        return {
            "document_type": "marking_scheme" if re.search(r"Mark\s+Scheme", compact, re.I) else None,
            "board": board,
            "qualification": self._normalise_whitespace(qualification_match.group(1))
            if qualification_match
            else None,
            "subject": self._normalise_whitespace(subject_match.group(1)) if subject_match else None,
            "specification_code": specification_code,
            "paper": paper_component,
            "paper_code": f"{specification_code}/{paper_component}"
            if specification_code and paper_component
            else None,
            "series": self._normalise_whitespace(series_match.group(0)) if series_match else None,
            "question_paper_log_number": log_match.group(1).upper() if log_match else None,
            "publication_code": publication_match.group(1).upper() if publication_match else None,
        }

    @staticmethod
    def _cell_text(cell: dict[str, Any] | None) -> str:
        return MarkingSchemeParser._normalise_whitespace(cell.get("text")) if cell else ""

    def _table_rows(self, table: dict[str, Any], page_number: int) -> list[dict[str, Any]]:
        rows = table.get("rows", [])
        if not rows:
            return []
        width = max((len(row.get("cells", [])) for row in rows), default=0)
        header_by_column: list[str] = []
        for column in range(width):
            header_by_column.append(
                " ".join(
                    self._cell_text(row.get("cells", [])[column])
                    for row in rows[: min(2, len(rows))]
                    if column < len(row.get("cells", []))
                ).strip()
            )

        def find_column(label: str) -> int | None:
            return next(
                (index for index, value in enumerate(header_by_column) if label in value.lower()),
                None,
            )

        answer_index = find_column("answer")
        notes_index = find_column("notes")
        marks_index = find_column("marks")
        if answer_index is None or notes_index is None or marks_index is None:
            return []

        header_end = 0
        for index, row in enumerate(rows[:2]):
            row_text = " ".join(self._cell_text(cell) for cell in row.get("cells", []))
            if any(label in row_text.lower() for label in ("question", "answer", "notes", "marks", "number")):
                header_end = index + 1

        logical_rows: list[dict[str, Any]] = []
        for row in rows[header_end:]:
            cells = row.get("cells", [])
            padded = list(cells) + [None] * max(0, width - len(cells))
            question_reference = self._normalise_whitespace(
                " ".join(self._cell_text(cell) for cell in padded[:answer_index])
            )
            answer = self._cell_text(padded[answer_index])
            notes = self._cell_text(padded[notes_index])
            marks_text = self._cell_text(padded[marks_index])
            mark_values = [int(value) for value in re.findall(r"(?<!\d)\d+(?!\d)", marks_text)]
            if not any((question_reference, answer, notes, marks_text)):
                continue
            logical_rows.append(
                {
                    "question_reference": question_reference or None,
                    "answer": answer or None,
                    "examiner_notes": notes or None,
                    "marks": sum(mark_values) if mark_values else None,
                    "marks_breakdown": mark_values,
                    "marks_text": marks_text or None,
                    "source_page": page_number,
                    "source_table": table.get("table_number"),
                    "source_row": row.get("row_number"),
                    "source_bounding_box": table.get("bounding_box"),
                    "requires_visual_reference": not bool(answer),
                }
            )
        return logical_rows

    def _continuation_row(self, page: dict[str, Any]) -> dict[str, Any] | None:
        """Recover borderless continuation content using the previous table's column bands."""
        lines = page.get("lines", [])
        if page.get("tables") or not lines:
            return None
        footer_lines = {
            line.get("line_number")
            for line in lines
            if TOTAL_PATTERN.search(str(line.get("text", "")))
        }
        reference: str | None = None
        answer_parts: list[str] = []
        note_parts: list[str] = []
        marks: list[int] = []

        for line in lines:
            if line.get("line_number") in footer_lines:
                continue
            text = self._normalise_whitespace(str(line.get("text", "")))
            bbox = line.get("bounding_box") or [0, 0, 0, 0]
            x = float(bbox[0]) if bbox else 0
            if not text or text.lower() in {"question", "number", "answer", "notes", "marks"}:
                continue
            if PART_PATTERN.fullmatch(text) and x < 125:
                reference = text
            elif x >= 490 and text.isdigit():
                marks.append(int(text))
            elif x >= 370:
                note_parts.append(text)
            else:
                answer_parts.append(text)

        if not any((reference, answer_parts, note_parts, marks)):
            return None
        return {
            "question_reference": reference,
            "answer": self._normalise_whitespace(" ".join(answer_parts)) or None,
            "examiner_notes": self._normalise_whitespace(" ".join(note_parts)) or None,
            "marks": sum(marks) if marks else None,
            "marks_breakdown": marks,
            "marks_text": " ".join(str(value) for value in marks) or None,
            "source_page": page["page_number"],
            "source_table": None,
            "source_row": None,
            "source_bounding_box": None,
            "requires_visual_reference": not bool(answer_parts),
        }

    @staticmethod
    def _top_level_question_number(reference: str | None) -> str | None:
        match = TOP_LEVEL_REFERENCE_PATTERN.match(reference or "")
        return match.group("number") if match else None

    def _layout_questions(self, pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        questions: list[dict[str, Any]] = []
        rows_by_question: dict[str, list[dict[str, Any]]] = {}
        pages_by_question: dict[str, list[dict[str, Any]]] = {}
        unassigned_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
        current_question_number: str | None = None

        def append_row(
            number: str,
            row: dict[str, Any],
            source_page: dict[str, Any],
        ) -> None:
            rows_by_question.setdefault(number, []).append(row)
            source_pages = pages_by_question.setdefault(number, [])
            if not any(
                page["page_number"] == source_page["page_number"] for page in source_pages
            ):
                source_pages.append(source_page)

        for page in pages:
            text = str(page.get("text", ""))
            totals = list(TOTAL_PATTERN.finditer(text))
            is_marking_page = (
                bool(page.get("tables"))
                or bool(totals)
                or current_question_number is not None
            )
            if not is_marking_page:
                continue

            page_rows: list[dict[str, Any]] = []
            for table in page.get("tables", []):
                page_rows.extend(self._table_rows(table, int(page["page_number"])))
            continuation = self._continuation_row(page)
            if continuation:
                page_rows.append(continuation)

            for row in page_rows:
                explicit_number = self._top_level_question_number(
                    row.get("question_reference")
                )
                if explicit_number:
                    current_question_number = explicit_number
                if current_question_number is None:
                    unassigned_rows.append((row, page))
                    continue
                append_row(current_question_number, row, page)

            if totals and unassigned_rows:
                fallback_number = totals[0].group("number")
                for row, source_page in unassigned_rows:
                    append_row(fallback_number, row, source_page)
                unassigned_rows = []

            for total in totals:
                number = total.group("number")
                maximum_marks = int(total.group("marks"))
                marking_rows = rows_by_question.pop(number, [])
                source_pages = pages_by_question.pop(number, [])

                criteria: list[dict[str, Any]] = []
                for index, row in enumerate(marking_rows, start=1):
                    description = row.get("answer") or (
                        "Visual or diagram-based answer; inspect the referenced source page."
                    )
                    criteria.append(
                        {
                            "criterion_id": f"q-{number}-c{index}",
                            "question_reference": row.get("question_reference"),
                            "description": description,
                            "examiner_notes": row.get("examiner_notes"),
                            "marks": row.get("marks"),
                            "marks_breakdown": row.get("marks_breakdown", []),
                            "accepted_alternatives": [],
                            "evidence_type": "visual" if row.get("requires_visual_reference") else "text_or_working",
                            "source_page": row.get("source_page"),
                            "source_table": row.get("source_table"),
                            "requires_visual_reference": row.get("requires_visual_reference", False),
                        }
                    )

                page_numbers = [int(source_page["page_number"]) for source_page in source_pages]
                image_paths = [
                    source_page.get("image_path")
                    for source_page in source_pages
                    if source_page.get("image_path")
                ]
                known_row_marks = sum(row.get("marks") or 0 for row in marking_rows)
                questions.append(
                    {
                        "question_id": f"q-{number}",
                        "question_number": number,
                        "parent_question_id": None,
                        "question_prompt": None,
                        "maximum_marks": maximum_marks,
                        "expected_response": self._normalise_whitespace(
                            " ".join(row.get("answer") or "" for row in marking_rows)
                        )
                        or None,
                        "criteria": criteria,
                        "marking_scheme": {
                            "rows": marking_rows,
                            "declared_question_total": maximum_marks,
                            "detected_row_marks_total": known_row_marks,
                            "row_marks_match_declared_total": known_row_marks == maximum_marks,
                        },
                        "source_references": [
                            {"page": page_number, "image_path": image_path}
                            for page_number, image_path in zip(page_numbers, image_paths, strict=False)
                        ],
                    }
                )
                if current_question_number == number:
                    current_question_number = None

        return questions

    def _parse_native(self, upload_reference: str, result: dict[str, Any]) -> dict[str, Any]:
        pages = result.get("pages", [])
        metadata = self._metadata(pages)
        questions = self._layout_questions(pages)
        numbers = [int(question["question_number"]) for question in questions]
        maximum_marks = sum(int(question["maximum_marks"]) for question in questions)
        expected_numbers = list(range(1, len(numbers) + 1))
        warnings: list[str] = []

        if not questions:
            warnings.append("No explicit question-total boundaries were detected.")
        if numbers != expected_numbers:
            warnings.append(
                f"Top-level question sequence is incomplete: detected {numbers or 'none'}, expected {expected_numbers or 'none'}."
            )
        if not metadata.get("paper_code"):
            warnings.append("The source paper code could not be extracted from the front matter.")
        empty_schemes = [question["question_number"] for question in questions if not question["criteria"]]
        if empty_schemes:
            warnings.append(f"No marking rows were recovered for questions: {', '.join(empty_schemes)}")
        row_total_mismatches = [
            question["question_number"]
            for question in questions
            if not question["marking_scheme"]["row_marks_match_declared_total"]
        ]
        if row_total_mismatches:
            warnings.append(
                "Some table rows contain combined or visual marking points; declared footer totals remain authoritative for questions: "
                + ", ".join(row_total_mismatches)
            )

        is_valid = (
            bool(questions)
            and numbers == expected_numbers
            and bool(metadata.get("paper_code"))
            and not empty_schemes
            and maximum_marks > 0
        )
        return {
            "schema_version": self.schema_version,
            "upload_reference": upload_reference,
            "paper_number": metadata.get("paper_code") or upload_reference,
            "document_metadata": metadata,
            "total_questions": len(questions),
            "maximum_marks": maximum_marks or None,
            "maximum_marks_source": "computed_from_question_totals" if questions else None,
            "questions": questions,
            "raw_page_count": len(pages),
            "extraction": {
                "engine": result.get("engine"),
                "model": result.get("model"),
                "quality": result.get("quality"),
            },
            "validation": {
                "is_valid": is_valid,
                "question_numbers_unique": len(numbers) == len(set(numbers)),
                "question_sequence_complete": numbers == expected_numbers,
                "all_question_marks_detected": bool(questions)
                and all(question["maximum_marks"] is not None for question in questions),
                "question_totals_sum": maximum_marks or None,
                "warnings": warnings,
            },
        }

    def _parse_ocr(self, upload_reference: str, result: dict[str, Any]) -> dict[str, Any]:
        """Conservative fallback: never report weak line OCR as grading-ready."""
        questions: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        criterion_sequence = 0

        for page in result.get("pages", []):
            page_number = int(page["page_number"])
            for line in page.get("lines", []):
                text = str(line.get("text", "")).strip()
                if not text or TOTAL_PATTERN.search(text):
                    continue
                match = QUESTION_PATTERN.match(text)
                if match:
                    number = re.sub(r"\s+", "", match.group("number")).lower()
                    body, marks = self._extract_marks(match.group("body"))
                    parent_number = self._parent_number(number)
                    current = {
                        "question_id": self._question_id(number),
                        "question_number": number,
                        "parent_question_id": self._question_id(parent_number) if parent_number else None,
                        "question_prompt": None,
                        "maximum_marks": marks,
                        "expected_response": body,
                        "criteria": [],
                        "source_references": [{"page": page_number, "line": line.get("line_number")}],
                    }
                    questions.append(current)
                    criterion_sequence += 1
                    current["criteria"].append(
                        {
                            "criterion_id": f"{current['question_id']}-c{criterion_sequence}",
                            "description": body,
                            "marks": marks,
                            "source_page": page_number,
                        }
                    )
                elif current is not None:
                    description, marks = self._extract_marks(text)
                    criterion_sequence += 1
                    current["criteria"].append(
                        {
                            "criterion_id": f"{current['question_id']}-c{criterion_sequence}",
                            "description": description,
                            "marks": marks,
                            "source_page": page_number,
                        }
                    )

        counts = Counter(question["question_number"] for question in questions)
        duplicates = [number for number, count in counts.items() if count > 1]
        missing_marks = [question["question_number"] for question in questions if question["maximum_marks"] is None]
        warnings = [
            "Image-only document used line-level TrOCR. Layout/table-aware OCR is required before this scheme can be graded."
        ]
        if duplicates:
            warnings.append(f"Duplicate question numbers detected: {', '.join(duplicates)}")
        if missing_marks:
            warnings.append(f"Marks could not be detected for: {', '.join(missing_marks)}")
        return {
            "schema_version": self.schema_version,
            "upload_reference": upload_reference,
            "paper_number": upload_reference,
            "document_metadata": {},
            "total_questions": len(questions),
            "maximum_marks": None,
            "maximum_marks_source": None,
            "questions": questions,
            "raw_page_count": len(result.get("pages", [])),
            "extraction": {"engine": result.get("engine"), "model": result.get("model")},
            "validation": {
                "is_valid": False,
                "question_numbers_unique": not duplicates,
                "question_sequence_complete": False,
                "all_question_marks_detected": not missing_marks and bool(questions),
                "question_totals_sum": None,
                "warnings": warnings,
            },
        }

    def parse(self, paper_number: str, extraction_result: dict[str, Any]) -> dict[str, Any]:
        if extraction_result.get("engine") == "pymupdf-native":
            return self._parse_native(paper_number, extraction_result)
        return self._parse_ocr(paper_number, extraction_result)
