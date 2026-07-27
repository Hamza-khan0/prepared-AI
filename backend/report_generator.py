"""Generate a polished examiner report PDF from a validated grading JSON file.

The grading engine remains the authority for marks and feedback.  This module
only validates, organises, and renders that data into a stable A4 report.

Command-line usage::

    python -m backend.report_generator grading_report.json
    python -m backend.report_generator grading_report.json --output output.pdf

The input may be either a grading-result object itself or an envelope with a
``grading_result``/``report_json`` field plus optional ``student_profile``,
``exam``, and ``report_draft`` metadata.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    KeepTogether,
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .grading_schema import (
    GRADING_RESULT_JSON_SCHEMA,
    LEGACY_GRADING_RESULT_JSON_SCHEMA,
)


class ReportGenerationError(ValueError):
    """Raised when report input or generated output is invalid."""


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT_ROOT = _PROJECT_ROOT / "output" / "pdf"
_MAX_JSON_BYTES = 5 * 1024 * 1024
_MAX_TEXT_LENGTH = 20_000
_MAX_LIST_ITEMS = 500
_EPSILON = 1e-6
_DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)
_CONTROL_CHARACTER = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")
_QUESTION_NUMBER = re.compile(r"^(?:q(?:uestion)?[-_\s]*)?(.+)$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class QuestionReport:
    question_id: str
    display_id: str
    topic: str
    awarded_marks: float
    maximum_marks: float
    examiner_comment: str
    improvement: str
    flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ImprovementItem:
    priority: str
    action: str
    success_criterion: str


@dataclass(frozen=True, slots=True)
class ReportData:
    candidate_name: str
    registration_number: str | None
    subject: str
    board_and_level: str
    paper: str
    paper_number: str
    examination_series: str | None
    teacher_name: str | None
    class_section: str | None
    awarded_marks: float
    maximum_marks: float
    percentage: float
    indicative_grade: str | None
    grade_callout: str | None
    grade_note: str | None
    basis_of_assessment: str
    overall_summary: tuple[str, ...]
    strengths: tuple[str, ...]
    priority_areas: tuple[str, ...]
    questions: tuple[QuestionReport, ...]
    improvement_intro: str
    improvement_plan: tuple[ImprovementItem, ...]
    revision_programme: tuple[tuple[str, str], ...]
    grade_interpretation: str | None
    final_assessment: str
    references: tuple[str, ...]
    requires_review: bool
    review_message: str | None

    @property
    def report_title(self) -> str:
        if self.subject.lower() == "examination":
            return "EXAMINATION PERFORMANCE REPORT"
        return f"{self.subject.upper()} EXAMINATION PERFORMANCE REPORT"

    @property
    def footer_title(self) -> str:
        if self.subject.lower() == "examination":
            return "Examination Performance Report"
        return f"{self.subject.title()} Examination Performance Report"


@dataclass(frozen=True, slots=True)
class _FontFamily:
    regular: str
    bold: str


def generate_report_from_json(
    input_json: str | Path,
    output_pdf: str | Path | None = None,
) -> Path:
    """Load one JSON document and atomically create its report PDF."""

    input_path = Path(input_json).expanduser().resolve()
    if not input_path.is_file():
        raise ReportGenerationError(f"Input JSON does not exist: {input_path}")
    size = input_path.stat().st_size
    if size <= 0:
        raise ReportGenerationError("Input JSON is empty.")
    if size > _MAX_JSON_BYTES:
        raise ReportGenerationError(
            f"Input JSON exceeds the {_MAX_JSON_BYTES}-byte safety limit."
        )
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReportGenerationError("Input is not a readable UTF-8 JSON file.") from exc
    if not isinstance(payload, Mapping):
        raise ReportGenerationError("Report input must be a JSON object.")

    data = build_report_data(payload)
    destination = (
        Path(output_pdf).expanduser()
        if output_pdf is not None
        else _default_output_path(data)
    )
    return render_report_pdf(data, destination)


def build_report_data(payload: Mapping[str, Any]) -> ReportData:
    """Validate a report envelope and map it to deterministic display data."""

    grading_result = _grading_result_from_payload(payload)
    _validate_grading_result_for_report(grading_result)

    profile = _mapping_from_candidates(
        payload,
        ("student_profile", "student", "profile", "candidate"),
    )
    exam = _mapping_from_candidates(payload, ("exam", "exam_context", "batch_context"))
    draft = _draft_from_payload(payload)
    summary = _as_mapping(grading_result["summary"], "grading_result.summary")

    student_id = _clean_text(grading_result["student_id"], "student_id")
    candidate_name = _first_text(
        profile.get("student_name"),
        profile.get("candidate_name"),
        profile.get("name"),
        payload.get("student_name"),
        default=student_id,
    )
    registration_number = _optional_first_text(
        profile.get("registration_number"),
        profile.get("reg_no"),
        profile.get("registration_no"),
        payload.get("registration_number"),
    )
    subject = _first_text(
        exam.get("subject"),
        payload.get("subject"),
        draft.get("subject"),
        default="Examination",
    )
    paper_number = _clean_text(grading_result["paper_number"], "paper_number")
    paper = _first_text(
        exam.get("paper_title"),
        exam.get("paper"),
        draft.get("paper_title"),
        default=paper_number,
    )
    board = _optional_first_text(
        exam.get("exam_board"),
        exam.get("board"),
        payload.get("exam_board"),
    )
    grade_level = _optional_first_text(
        exam.get("grade_level"),
        exam.get("qualification"),
        payload.get("grade_level"),
    )
    board_and_level = _join_nonempty((board, grade_level), " - ") or "School examination"
    examination_series = _optional_first_text(
        exam.get("examination_series"),
        exam.get("series"),
        exam.get("exam_date"),
        draft.get("examination_series"),
    )
    teacher_name = _optional_first_text(
        profile.get("teacher_name"),
        exam.get("teacher_name"),
        payload.get("teacher_name"),
    )
    class_section = _optional_first_text(
        profile.get("class_section"),
        exam.get("class_section"),
        payload.get("class_section"),
    )

    awarded_marks = _mark(summary["awarded_marks"], "summary.awarded_marks")
    maximum_marks = _mark(summary["maximum_marks"], "summary.maximum_marks")
    if maximum_marks <= 0:
        raise ReportGenerationError("summary.maximum_marks must be greater than zero.")
    percentage = awarded_marks / maximum_marks * 100

    grade_boundaries = _grade_boundaries(exam, draft)
    explicit_grade = _optional_first_text(
        exam.get("indicative_component_grade"),
        exam.get("indicative_grade"),
        draft.get("indicative_component_grade"),
    )
    indicative_grade = explicit_grade or _derive_grade(awarded_marks, grade_boundaries)
    grade_callout = _optional_first_text(
        draft.get("grade_callout"),
        exam.get("grade_callout"),
    )
    if grade_callout is None and indicative_grade and grade_boundaries:
        grade_callout = _build_grade_callout(
            awarded_marks,
            indicative_grade,
            grade_boundaries,
        )
    grade_note = _optional_first_text(
        draft.get("grade_note"),
        exam.get("grade_note"),
    )
    if indicative_grade and grade_note is None:
        grade_note = (
            "The grade shown is indicative for this individual paper only. "
            "A final subject grade may depend on other components and the "
            "awarding body's published rules."
        )

    strengths = _string_tuple(summary.get("strengths"), "summary.strengths")
    improvements = _string_tuple(summary.get("improvements"), "summary.improvements")
    overall_summary = _summary_paragraphs(
        draft,
        candidate_name=candidate_name,
        awarded_marks=awarded_marks,
        maximum_marks=maximum_marks,
        percentage=percentage,
        strengths=strengths,
        improvements=improvements,
    )
    basis_of_assessment = _optional_first_text(
        draft.get("basis_of_assessment"),
        exam.get("basis_of_assessment"),
    ) or (
        f"This report organises the validated grading result for {paper_number}. "
        "Marks, criterion outcomes and examiner feedback are reproduced from the "
        "stored grading JSON; the PDF renderer does not alter or recalculate "
        "examiner judgements."
    )

    question_details = _question_detail_map(draft)
    question_topics = _question_topic_map(exam, draft)
    questions = tuple(
        _question_report(
            item,
            detail=question_details.get(str(item["question_id"]), {}),
            topic=question_topics.get(str(item["question_id"])),
        )
        for item in grading_result["questions"]
    )

    improvement_plan = _improvement_plan(draft, improvements)
    improvement_intro = _optional_first_text(draft.get("improvement_intro")) or (
        "The priorities below translate the grading feedback into specific, "
        "observable actions for the next assessment cycle."
    )
    revision_programme = _revision_programme(draft, improvement_plan)

    grade_interpretation = _optional_first_text(
        draft.get("grade_interpretation"),
        exam.get("grade_interpretation"),
    )
    if grade_interpretation is None and indicative_grade and grade_boundaries:
        grade_interpretation = _build_grade_interpretation(
            awarded_marks,
            maximum_marks,
            indicative_grade,
            grade_boundaries,
        )

    final_assessment = _optional_first_text(draft.get("final_assessment")) or (
        f"{candidate_name} achieved {_format_mark(awarded_marks)} out of "
        f"{_format_mark(maximum_marks)} ({percentage:.1f}%). "
        + (
            f"The strongest evidence was in {_natural_list(strengths)}. "
            if strengths
            else ""
        )
        + (
            f"The next assessment should focus on {_natural_list(improvements)}."
            if improvements
            else "No specific improvement priorities were recorded."
        )
    )
    references = _references(
        draft,
        exam,
        paper_number=paper_number,
        marking_scheme_version=_clean_text(
            _as_mapping(grading_result["provenance"], "provenance")[
                "marking_scheme_version"
            ],
            "marking_scheme_version",
        ),
    )
    requires_review = bool(
        payload.get("report_requires_review", payload.get("requires_review", False))
    )
    review_message = _optional_first_text(
        payload.get("review_message"),
        draft.get("review_message"),
    )
    if requires_review and review_message is None:
        review_message = (
            "This report has been retained for human approval. Review flagged "
            "evidence and low-confidence criteria before releasing it."
        )

    return ReportData(
        candidate_name=candidate_name,
        registration_number=registration_number,
        subject=subject,
        board_and_level=board_and_level,
        paper=paper,
        paper_number=paper_number,
        examination_series=examination_series,
        teacher_name=teacher_name,
        class_section=class_section,
        awarded_marks=awarded_marks,
        maximum_marks=maximum_marks,
        percentage=percentage,
        indicative_grade=indicative_grade,
        grade_callout=grade_callout,
        grade_note=grade_note,
        basis_of_assessment=basis_of_assessment,
        overall_summary=overall_summary,
        strengths=strengths,
        priority_areas=improvements,
        questions=questions,
        improvement_intro=improvement_intro,
        improvement_plan=improvement_plan,
        revision_programme=revision_programme,
        grade_interpretation=grade_interpretation,
        final_assessment=final_assessment,
        references=references,
        requires_review=requires_review,
        review_message=review_message,
    )


def render_report_pdf(data: ReportData, output_pdf: str | Path) -> Path:
    """Render ``ReportData`` to an atomic, validated A4 PDF."""

    output_path = Path(output_pdf).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fonts = _register_fonts()
    styles = _build_styles(fonts)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".pdf.tmp",
        dir=output_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        document = SimpleDocTemplate(
            str(temporary_path),
            pagesize=A4,
            rightMargin=18 * mm,
            leftMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=22 * mm,
            title=f"{data.candidate_name} {data.footer_title}",
            author="AI Examiner",
            subject=f"{data.paper} - examiner-style academic assessment",
        )
        story = _build_story(data, styles, fonts)

        def draw_page(canvas: Any, doc: Any) -> None:
            _draw_footer(
                canvas,
                doc,
                fonts=fonts,
                footer_title=data.footer_title,
            )

        document.build(
            story,
            onFirstPage=draw_page,
            onLaterPages=draw_page,
        )
        _validate_generated_pdf(temporary_path)
        os.replace(temporary_path, output_path)
    except ReportGenerationError:
        temporary_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        temporary_path.unlink(missing_ok=True)
        raise ReportGenerationError("The report PDF could not be generated.") from exc
    return output_path


def _build_story(
    data: ReportData,
    styles: StyleSheet1,
    fonts: _FontFamily,
) -> list[Any]:
    story: list[Any] = []
    usable_width = A4[0] - 36 * mm

    story.extend(
        [
            Spacer(1, 8 * mm),
            Paragraph(data.report_title, styles["ReportTitle"]),
            Spacer(1, 2 * mm),
            Paragraph(_escape(data.board_and_level), styles["ReportSubtitle"]),
            Spacer(1, 12 * mm),
        ]
    )
    cover_rows: list[list[Any]] = [
        [_p("Candidate", styles["TableHeader"]), _p(data.candidate_name, styles["Body"])],
    ]
    if data.registration_number:
        cover_rows.append(
            [
                _p("Registration number", styles["TableHeader"]),
                _p(data.registration_number, styles["Body"]),
            ]
        )
    cover_rows.append(
        [_p("Paper", styles["TableHeader"]), _p(data.paper, styles["Body"])]
    )
    if data.examination_series:
        cover_rows.append(
            [
                _p("Examination series", styles["TableHeader"]),
                _p(data.examination_series, styles["Body"]),
            ]
        )
    if data.teacher_name:
        cover_rows.append(
            [
                _p("Teacher", styles["TableHeader"]),
                _p(data.teacher_name, styles["Body"]),
            ]
        )
    if data.class_section:
        cover_rows.append(
            [
                _p("Class / section", styles["TableHeader"]),
                _p(data.class_section, styles["Body"]),
            ]
        )
    cover_rows.extend(
        [
            [
                _p("Maximum mark", styles["TableHeader"]),
                _p(_format_mark(data.maximum_marks), styles["Body"]),
            ],
            [
                _p("Mark awarded", styles["TableHeader"]),
                _p(
                    f"<b>{_format_mark(data.awarded_marks)} / "
                    f"{_format_mark(data.maximum_marks)}</b>",
                    styles["Body"],
                    already_escaped=True,
                ),
            ],
            [
                _p("Percentage", styles["TableHeader"]),
                _p(f"<b>{data.percentage:.1f}%</b>", styles["Body"], already_escaped=True),
            ],
        ]
    )
    if data.indicative_grade:
        cover_rows.append(
            [
                _p("Indicative component grade", styles["TableHeader"]),
                _p(f"<b>{_escape(data.indicative_grade)}</b>", styles["Body"], already_escaped=True),
            ]
        )
    cover_table = Table(
        cover_rows,
        colWidths=[52 * mm, usable_width - 52 * mm],
        hAlign="CENTER",
    )
    cover_table.setStyle(_cover_table_style(fonts))
    story.extend([cover_table, Spacer(1, 8 * mm)])

    if data.grade_callout:
        callout = Table(
            [[_p(f"<b>{_escape(data.grade_callout)}</b>", styles["Callout"], already_escaped=True)]],
            colWidths=[usable_width],
        )
        callout.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 1, colors.black),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8 * mm),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8 * mm),
                    ("TOPPADDING", (0, 0), (-1, -1), 5 * mm),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5 * mm),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        story.extend([callout, Spacer(1, 7 * mm)])

    if data.requires_review and data.review_message:
        review = Table(
            [
                [
                    _p(
                        f"<b>Human approval required:</b> {_escape(data.review_message)}",
                        styles["Body"],
                        already_escaped=True,
                    )
                ]
            ],
            colWidths=[usable_width],
        )
        review.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF2CC")),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#806000")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5 * mm),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5 * mm),
                    ("TOPPADDING", (0, 0), (-1, -1), 3 * mm),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3 * mm),
                ]
            )
        )
        story.extend([review, Spacer(1, 6 * mm)])

    if data.grade_note:
        story.extend(
            [
                _labelled_paragraph("Important", data.grade_note, styles),
                Spacer(1, 6 * mm),
            ]
        )
    story.extend(
        [
            Paragraph("Basis of assessment", styles["SectionHeading"]),
            _p(data.basis_of_assessment, styles["Body"]),
            PageBreak(),
            Paragraph("1. Overall Examiner Summary", styles["MajorHeading"]),
        ]
    )
    for paragraph in data.overall_summary:
        story.extend([_p(paragraph, styles["Body"]), Spacer(1, 2.5 * mm)])
    if data.strengths:
        story.extend(
            [
                Paragraph("Key strengths", styles["SectionHeading"]),
                *_bullet_paragraphs(data.strengths, styles),
                Spacer(1, 2 * mm),
            ]
        )
    if data.priority_areas:
        story.extend(
            [
                Paragraph("Priority areas", styles["SectionHeading"]),
                *_bullet_paragraphs(data.priority_areas, styles),
                Spacer(1, 4 * mm),
            ]
        )

    mark_rows: list[list[Any]] = [
        [
            _p("Question", styles["TableHeader"]),
            _p("Topic", styles["TableHeader"]),
            _p("Awarded", styles["TableHeader"]),
            _p("Available", styles["TableHeader"]),
        ]
    ]
    for question in data.questions:
        mark_rows.append(
            [
                _p(question.display_id, styles["TableCell"]),
                _p(question.topic, styles["TableCell"]),
                _p(_format_mark(question.awarded_marks), styles["TableCell"]),
                _p(_format_mark(question.maximum_marks), styles["TableCell"]),
            ]
        )
    mark_rows.append(
        [
            _p("<b>TOTAL</b>", styles["TableCell"], already_escaped=True),
            "",
            _p(
                f"<b>{_format_mark(data.awarded_marks)}</b>",
                styles["TableCell"],
                already_escaped=True,
            ),
            _p(
                f"<b>{_format_mark(data.maximum_marks)}</b>",
                styles["TableCell"],
                already_escaped=True,
            ),
        ]
    )
    marks_table = LongTable(
        mark_rows,
        colWidths=[24 * mm, 96 * mm, 27 * mm, 27 * mm],
        repeatRows=1,
        hAlign="CENTER",
    )
    marks_table.setStyle(_marks_table_style())
    story.extend([marks_table, PageBreak()])

    story.append(Paragraph("2. Detailed Question-by-Question Marking", styles["MajorHeading"]))
    for question in data.questions:
        story.extend(_question_story(question, styles))

    story.extend(
        [
            PageBreak(),
            Paragraph("3. Recommended Improvement Plan", styles["MajorHeading"]),
            _p(data.improvement_intro, styles["Body"]),
            Spacer(1, 3 * mm),
        ]
    )
    if data.improvement_plan:
        plan_rows: list[list[Any]] = [
            [
                _p("Priority", styles["TableHeader"]),
                _p("Action", styles["TableHeader"]),
                _p("Success criterion", styles["TableHeader"]),
            ]
        ]
        for item in data.improvement_plan:
            plan_rows.append(
                [
                    _p(item.priority, styles["TableCell"]),
                    _p(item.action, styles["TableCell"]),
                    _p(item.success_criterion, styles["TableCell"]),
                ]
            )
        plan_table = LongTable(
            plan_rows,
            colWidths=[34 * mm, 84 * mm, 56 * mm],
            repeatRows=1,
        )
        plan_table.setStyle(_marks_table_style(include_total_row=False))
        story.extend([plan_table, Spacer(1, 6 * mm)])

    if data.revision_programme:
        story.append(Paragraph("Suggested short revision programme", styles["SectionHeading"]))
        for period, focus in data.revision_programme:
            story.append(_labelled_paragraph(period, focus, styles))
        story.append(Spacer(1, 4 * mm))

    next_section = 4
    if data.grade_interpretation:
        story.extend(
            [
                Paragraph(f"{next_section}. Grade Interpretation", styles["MajorHeading"]),
                _p(data.grade_interpretation, styles["Body"]),
                Spacer(1, 4 * mm),
            ]
        )
        next_section += 1
    story.extend(
        [
            Paragraph(f"{next_section}. Final Assessment", styles["MajorHeading"]),
            _p(data.final_assessment, styles["Body"]),
            Spacer(1, 5 * mm),
            Paragraph("Reference documents", styles["SectionHeading"]),
            *_bullet_paragraphs(data.references, styles),
        ]
    )
    return story


def _question_story(question: QuestionReport, styles: StyleSheet1) -> list[Any]:
    title = Paragraph(
        f"Question {_escape(question.display_id)} - {_escape(question.topic)}",
        styles["QuestionHeading"],
    )
    mark_table = Table(
        [
            [
                _p("Mark", styles["TableHeader"]),
                _p(
                    f"<b>{_format_mark(question.awarded_marks)}/"
                    f"{_format_mark(question.maximum_marks)}</b>",
                    styles["TableCell"],
                    already_escaped=True,
                ),
            ]
        ],
        colWidths=[22 * mm, 28 * mm],
        hAlign="CENTER",
    )
    mark_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.7, colors.black),
                ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#E0E0E0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3 * mm),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3 * mm),
                ("TOPPADDING", (0, 0), (-1, -1), 2 * mm),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2 * mm),
            ]
        )
    )
    heading_group = KeepTogether([title, Spacer(1, 1.5 * mm), mark_table, Spacer(1, 3 * mm)])
    flows: list[Any] = [
        CondPageBreak(58 * mm),
        heading_group,
        _labelled_paragraph("Examiner comment", question.examiner_comment, styles),
        Spacer(1, 2 * mm),
        _labelled_paragraph("Improvement", question.improvement, styles),
    ]
    if question.flags:
        flows.extend(
            [
                Spacer(1, 2 * mm),
                _labelled_paragraph(
                    "Review note",
                    _natural_list(question.flags),
                    styles,
                ),
            ]
        )
    flows.append(Spacer(1, 6 * mm))
    return flows


def _draw_footer(
    canvas: Any,
    doc: Any,
    *,
    fonts: _FontFamily,
    footer_title: str,
) -> None:
    canvas.saveState()
    width, _ = A4
    line_y = 15 * mm
    canvas.setStrokeColor(colors.HexColor("#555555"))
    canvas.setLineWidth(0.45)
    canvas.line(18 * mm, line_y, width - 18 * mm, line_y)
    canvas.setFillColor(colors.black)
    canvas.setFont(fonts.regular, 7.5)
    canvas.drawString(18 * mm, 9.8 * mm, _pdf_canvas_text(footer_title))
    canvas.drawRightString(
        width - 18 * mm,
        9.8 * mm,
        f"Page {doc.page}",
    )
    canvas.restoreState()


def _build_styles(fonts: _FontFamily) -> StyleSheet1:
    styles = StyleSheet1()
    styles.add(
        ParagraphStyle(
            "Body",
            fontName=fonts.regular,
            fontSize=10,
            leading=14,
            spaceAfter=0,
            textColor=colors.black,
            allowWidows=0,
            allowOrphans=0,
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportTitle",
            parent=styles["Body"],
            fontName=fonts.bold,
            fontSize=19,
            leading=23,
            alignment=TA_CENTER,
            spaceAfter=0,
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportSubtitle",
            parent=styles["Body"],
            fontSize=11.5,
            leading=15,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            "MajorHeading",
            parent=styles["Body"],
            fontName=fonts.bold,
            fontSize=15,
            leading=18,
            spaceBefore=0,
            spaceAfter=3 * mm,
            keepWithNext=1,
        )
    )
    styles.add(
        ParagraphStyle(
            "SectionHeading",
            parent=styles["Body"],
            fontName=fonts.bold,
            fontSize=12.5,
            leading=15,
            spaceBefore=3 * mm,
            spaceAfter=2 * mm,
            keepWithNext=1,
        )
    )
    styles.add(
        ParagraphStyle(
            "QuestionHeading",
            parent=styles["Body"],
            fontName=fonts.bold,
            fontSize=12.5,
            leading=15,
            spaceAfter=0,
            keepWithNext=1,
        )
    )
    styles.add(
        ParagraphStyle(
            "TableHeader",
            parent=styles["Body"],
            fontName=fonts.bold,
            fontSize=8.5,
            leading=10.5,
        )
    )
    styles.add(
        ParagraphStyle(
            "TableCell",
            parent=styles["Body"],
            fontSize=8.5,
            leading=11,
        )
    )
    styles.add(
        ParagraphStyle(
            "Callout",
            parent=styles["Body"],
            fontName=fonts.bold,
            fontSize=11,
            leading=15,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            "Bullet",
            parent=styles["Body"],
            leftIndent=4 * mm,
            firstLineIndent=-3 * mm,
            alignment=TA_LEFT,
            spaceAfter=0.6 * mm,
        )
    )
    return styles


def _register_fonts() -> _FontFamily:
    candidates = [
        (
            Path(r"C:\Windows\Fonts\arial.ttf"),
            Path(r"C:\Windows\Fonts\arialbd.ttf"),
        ),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ),
    ]
    try:
        import reportlab

        bundled = Path(reportlab.__file__).resolve().parent / "fonts"
        candidates.append((bundled / "Vera.ttf", bundled / "VeraBd.ttf"))
    except Exception:
        pass
    for index, (regular_path, bold_path) in enumerate(candidates):
        if not regular_path.is_file() or not bold_path.is_file():
            continue
        regular_name = f"AIExaminerRegular{index}"
        bold_name = f"AIExaminerBold{index}"
        if regular_name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(regular_name, str(regular_path)))
        if bold_name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(bold_name, str(bold_path)))
        return _FontFamily(regular=regular_name, bold=bold_name)
    return _FontFamily(regular="Helvetica", bold="Helvetica-Bold")


def _cover_table_style(fonts: _FontFamily) -> TableStyle:
    return TableStyle(
        [
            ("GRID", (0, 0), (-1, -1), 0.7, colors.black),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E0E0E0")),
            ("FONTNAME", (0, 0), (0, -1), fonts.bold),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3 * mm),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3 * mm),
            ("TOPPADDING", (0, 0), (-1, -1), 3 * mm),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3 * mm),
        ]
    )


def _marks_table_style(*, include_total_row: bool = True) -> TableStyle:
    commands: list[tuple[Any, ...]] = [
        ("GRID", (0, 0), (-1, -1), 0.55, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9D9D9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.4 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.4 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2 * mm),
    ]
    if include_total_row:
        commands.append(
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#E7E7E7"))
        )
    return TableStyle(commands)


def _grading_result_from_payload(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    required = set(GRADING_RESULT_JSON_SCHEMA["required"])
    if required.issubset(payload):
        return payload
    for field in ("grading_result", "report_json", "result"):
        candidate = payload.get(field)
        if isinstance(candidate, Mapping):
            return candidate
    raise ReportGenerationError(
        "Input must contain a grading-result object in grading_result, "
        "report_json, result, or at the document root."
    )


def _validate_grading_result_for_report(result: Mapping[str, Any]) -> None:
    schema = (
        LEGACY_GRADING_RESULT_JSON_SCHEMA
        if result.get("schema_version") == "1.0"
        else GRADING_RESULT_JSON_SCHEMA
    )
    errors = sorted(
        Draft202012Validator(schema).iter_errors(result),
        key=lambda error: list(error.absolute_path),
    )
    if errors:
        error = errors[0]
        location = "$" + "".join(f"[{part!r}]" for part in error.absolute_path)
        raise ReportGenerationError(
            f"Grading result does not match the required schema at "
            f"{location}: {error.message}"
        )
    questions = result.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ReportGenerationError("grading_result.questions must not be empty.")
    if len(questions) > _MAX_LIST_ITEMS:
        raise ReportGenerationError("grading_result.questions is unreasonably large.")
    seen: set[str] = set()
    awarded_total = 0.0
    maximum_total = 0.0
    for index, raw_question in enumerate(questions):
        question = _as_mapping(raw_question, f"questions[{index}]")
        question_id = _clean_text(
            question.get("question_id"),
            f"questions[{index}].question_id",
        )
        if question_id in seen:
            raise ReportGenerationError(f"Duplicate question_id: {question_id}")
        seen.add(question_id)
        awarded = _mark(
            question.get("awarded_marks"),
            f"questions[{index}].awarded_marks",
        )
        maximum = _mark(
            question.get("maximum_marks"),
            f"questions[{index}].maximum_marks",
        )
        if awarded > maximum + _EPSILON:
            raise ReportGenerationError(
                f"Question {question_id} awarded marks exceed its maximum."
            )
        criteria = question.get("criteria_results")
        if not isinstance(criteria, list) or not criteria:
            raise ReportGenerationError(
                f"Question {question_id} must contain criterion results."
            )
        criterion_awarded = 0.0
        criterion_maximum = 0.0
        for criterion_index, raw_criterion in enumerate(criteria):
            criterion = _as_mapping(
                raw_criterion,
                f"questions[{index}].criteria_results[{criterion_index}]",
            )
            criterion_awarded += _mark(
                criterion.get("awarded_marks"),
                "criterion.awarded_marks",
            )
            criterion_maximum += _mark(
                criterion.get("maximum_marks"),
                "criterion.maximum_marks",
            )
        if not math.isclose(criterion_awarded, awarded, abs_tol=_EPSILON):
            raise ReportGenerationError(
                f"Question {question_id} criterion awards do not equal its total."
            )
        if not math.isclose(criterion_maximum, maximum, abs_tol=_EPSILON):
            raise ReportGenerationError(
                f"Question {question_id} criterion maxima do not equal its maximum."
            )
        awarded_total += awarded
        maximum_total += maximum
    summary = _as_mapping(result.get("summary"), "summary")
    if not math.isclose(
        awarded_total,
        _mark(summary.get("awarded_marks"), "summary.awarded_marks"),
        abs_tol=_EPSILON,
    ):
        raise ReportGenerationError("Question awards do not equal the summary total.")
    if not math.isclose(
        maximum_total,
        _mark(summary.get("maximum_marks"), "summary.maximum_marks"),
        abs_tol=_EPSILON,
    ):
        raise ReportGenerationError("Question maxima do not equal the summary maximum.")


def _draft_from_payload(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    for field in ("report_draft", "raw_draft", "draft"):
        candidate = payload.get(field)
        if isinstance(candidate, Mapping):
            return candidate
        if isinstance(candidate, str) and candidate.strip():
            return {"overall_examiner_summary": candidate}
    return {}


def _mapping_from_candidates(
    payload: Mapping[str, Any],
    fields: Sequence[str],
) -> Mapping[str, Any]:
    merged: dict[str, Any] = {}
    for field in reversed(fields):
        candidate = payload.get(field)
        if isinstance(candidate, Mapping):
            merged.update(candidate)
    return merged


def _summary_paragraphs(
    draft: Mapping[str, Any],
    *,
    candidate_name: str,
    awarded_marks: float,
    maximum_marks: float,
    percentage: float,
    strengths: Sequence[str],
    improvements: Sequence[str],
) -> tuple[str, ...]:
    value = draft.get("overall_examiner_summary", draft.get("overall_summary"))
    if isinstance(value, str) and value.strip():
        return (_clean_text(value, "overall_examiner_summary"),)
    if isinstance(value, list):
        paragraphs = _string_tuple(value, "overall_examiner_summary")
        if paragraphs:
            return paragraphs
    first = (
        f"{candidate_name} achieved {_format_mark(awarded_marks)} out of "
        f"{_format_mark(maximum_marks)} ({percentage:.1f}%)."
    )
    if strengths:
        first += f" The strongest recorded areas were {_natural_list(strengths)}."
    second = (
        f"The main priorities for improvement are {_natural_list(improvements)}."
        if improvements
        else "No specific improvement priorities were recorded in the grading result."
    )
    return (first, second)


def _question_detail_map(draft: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    raw = draft.get("question_details", draft.get("questions"))
    details: dict[str, Mapping[str, Any]] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            if isinstance(value, Mapping):
                details[str(key)] = value
    elif isinstance(raw, list):
        for item in raw[:_MAX_LIST_ITEMS]:
            if not isinstance(item, Mapping):
                continue
            question_id = item.get("question_id")
            if isinstance(question_id, str) and question_id.strip():
                details[question_id.strip()] = item
    return details


def _question_topic_map(
    exam: Mapping[str, Any],
    draft: Mapping[str, Any],
) -> dict[str, str]:
    topics: dict[str, str] = {}
    for source in (exam.get("question_topics"), draft.get("question_topics")):
        if isinstance(source, Mapping):
            for key, value in source.items():
                if isinstance(value, str) and value.strip():
                    topics[str(key)] = _clean_text(value, f"question_topics.{key}")
    for question_id, detail in _question_detail_map(draft).items():
        topic = detail.get("topic")
        if isinstance(topic, str) and topic.strip():
            topics[question_id] = _clean_text(topic, f"question_details.{question_id}.topic")
    return topics


def _question_report(
    question: Mapping[str, Any],
    *,
    detail: Mapping[str, Any],
    topic: str | None,
) -> QuestionReport:
    question_id = _clean_text(question["question_id"], "question_id")
    awarded = _mark(question["awarded_marks"], "awarded_marks")
    maximum = _mark(question["maximum_marks"], "maximum_marks")
    examiner_comment = _optional_first_text(
        detail.get("examiner_comment"),
        detail.get("comment"),
        question.get("feedback"),
    ) or "No examiner comment was supplied."
    improvement = _optional_first_text(
        detail.get("improvement"),
        detail.get("recommended_improvement"),
        question.get("improvement"),
    )
    if improvement is None:
        missed_feedback: list[str] = []
        for raw_criterion in question.get("criteria_results", []):
            if not isinstance(raw_criterion, Mapping):
                continue
            criterion_awarded = _mark(
                raw_criterion.get("awarded_marks"),
                "criterion.awarded_marks",
            )
            criterion_maximum = _mark(
                raw_criterion.get("maximum_marks"),
                "criterion.maximum_marks",
            )
            if criterion_awarded + _EPSILON >= criterion_maximum:
                continue
            feedback = raw_criterion.get("feedback")
            if isinstance(feedback, str) and feedback.strip():
                cleaned = _clean_text(feedback, "criterion.feedback")
                if cleaned not in missed_feedback:
                    missed_feedback.append(cleaned)
        if missed_feedback:
            improvement = " ".join(missed_feedback)
        elif math.isclose(awarded, maximum, abs_tol=_EPSILON):
            improvement = (
                "Maintain this standard and continue showing complete working "
                "and precise subject terminology."
            )
        else:
            improvement = (
                "Review the missed marking points and make each required step "
                "explicit in the next response."
            )
    flags = _string_tuple(question.get("flags"), f"{question_id}.flags")
    return QuestionReport(
        question_id=question_id,
        display_id=_display_question_id(question_id),
        topic=topic
        or _optional_first_text(
            detail.get("topic"),
            detail.get("title"),
            question.get("topic"),
        )
        or "Question response",
        awarded_marks=awarded,
        maximum_marks=maximum,
        examiner_comment=examiner_comment,
        improvement=improvement,
        flags=flags,
    )


def _improvement_plan(
    draft: Mapping[str, Any],
    improvements: Sequence[str],
) -> tuple[ImprovementItem, ...]:
    raw = draft.get("improvement_plan")
    items: list[ImprovementItem] = []
    if isinstance(raw, list):
        for index, value in enumerate(raw[:20], start=1):
            if not isinstance(value, Mapping):
                continue
            action = _optional_first_text(value.get("action"))
            if not action:
                continue
            priority = _optional_first_text(
                value.get("priority"),
                value.get("title"),
            ) or f"{index}. Priority"
            success = _optional_first_text(
                value.get("success_criterion"),
                value.get("success"),
            ) or "Improvement is demonstrated consistently in a timed response."
            items.append(
                ImprovementItem(
                    priority=priority,
                    action=action,
                    success_criterion=success,
                )
            )
    if items:
        return tuple(items)
    for index, improvement in enumerate(improvements[:5], start=1):
        items.append(
            ImprovementItem(
                # The complete instruction is already displayed in the Action
                # column. A stable short label keeps the narrower Priority
                # column readable without cutting student feedback mid-word.
                priority=f"{index}. Focus area",
                action=improvement,
                success_criterion=(
                    "The improvement is demonstrated accurately and consistently "
                    "in a timed response."
                ),
            )
        )
    return tuple(items)


def _revision_programme(
    draft: Mapping[str, Any],
    plan: Sequence[ImprovementItem],
) -> tuple[tuple[str, str], ...]:
    raw = draft.get("revision_programme", draft.get("revision_program"))
    output: list[tuple[str, str]] = []
    if isinstance(raw, Mapping):
        for period, focus in list(raw.items())[:12]:
            if isinstance(focus, str) and focus.strip():
                output.append(
                    (
                        _clean_text(period, "revision period"),
                        _clean_text(focus, "revision focus"),
                    )
                )
    elif isinstance(raw, list):
        for index, item in enumerate(raw[:12], start=1):
            if isinstance(item, Mapping):
                focus = _optional_first_text(item.get("focus"), item.get("action"))
                if focus:
                    period = _optional_first_text(
                        item.get("period"),
                        item.get("week"),
                    ) or f"Week {index}"
                    output.append((period, focus))
            elif isinstance(item, str) and item.strip():
                output.append((f"Week {index}", _clean_text(item, "revision focus")))
    if output:
        return tuple(output)
    return tuple(
        (f"Week {index}", item.action)
        for index, item in enumerate(plan[:4], start=1)
    )


def _grade_boundaries(
    exam: Mapping[str, Any],
    draft: Mapping[str, Any],
) -> tuple[tuple[str, float], ...]:
    raw = draft.get("grade_boundaries", exam.get("grade_boundaries"))
    boundaries: list[tuple[str, float]] = []
    if isinstance(raw, Mapping):
        for grade, mark in raw.items():
            try:
                boundaries.append((_grade_label(str(grade)), _mark(mark, "grade boundary")))
            except ReportGenerationError:
                continue
    elif isinstance(raw, list):
        for item in raw[:30]:
            if not isinstance(item, Mapping):
                continue
            grade = item.get("grade")
            mark = item.get("minimum_mark", item.get("mark"))
            if grade is None or mark is None:
                continue
            try:
                boundaries.append(
                    (_grade_label(str(grade)), _mark(mark, "grade boundary"))
                )
            except ReportGenerationError:
                continue
    unique = {grade: mark for grade, mark in boundaries}
    return tuple(sorted(unique.items(), key=lambda item: item[1], reverse=True))


def _derive_grade(
    awarded_marks: float,
    boundaries: Sequence[tuple[str, float]],
) -> str | None:
    for grade, threshold in boundaries:
        if awarded_marks + _EPSILON >= threshold:
            return grade
    return None


def _build_grade_callout(
    awarded_marks: float,
    grade: str,
    boundaries: Sequence[tuple[str, float]],
) -> str:
    current_threshold = next(
        (threshold for label, threshold in boundaries if label == grade),
        None,
    )
    next_threshold = next(
        (
            threshold
            for _, threshold in reversed(
                [item for item in boundaries if item[1] > (current_threshold or -1)]
            )
        ),
        None,
    )
    message = f"Using the supplied component boundaries, this result is {grade}."
    if next_threshold is not None:
        difference = next_threshold - awarded_marks
        if difference > _EPSILON:
            message += (
                f" It is {_format_mark(difference)} "
                f"{'mark' if math.isclose(difference, 1, abs_tol=_EPSILON) else 'marks'} "
                "below the next supplied boundary."
            )
    return message


def _build_grade_interpretation(
    awarded_marks: float,
    maximum_marks: float,
    grade: str,
    boundaries: Sequence[tuple[str, float]],
) -> str:
    boundary_text = ", ".join(
        f"{label} at {_format_mark(mark)}"
        for label, mark in boundaries[:8]
    )
    return (
        f"The supplied component boundaries were {boundary_text}. A score of "
        f"{_format_mark(awarded_marks)} out of {_format_mark(maximum_marks)} "
        f"therefore corresponds to {grade} for this paper. Component boundaries "
        "are indicators only unless the awarding body states otherwise."
    )


def _references(
    draft: Mapping[str, Any],
    exam: Mapping[str, Any],
    *,
    paper_number: str,
    marking_scheme_version: str,
) -> tuple[str, ...]:
    raw = draft.get("references", exam.get("references"))
    if isinstance(raw, list):
        values = _string_tuple(raw, "references")
        if values:
            return values
    return (
        f"Marking scheme for {paper_number} ({marking_scheme_version}).",
        "Candidate examination script supplied for assessment.",
        "Validated grading-result JSON used to generate this report.",
    )


def _default_output_path(data: ReportData) -> Path:
    candidate = _filename_component(data.candidate_name)
    paper = _filename_component(data.paper_number)
    return _DEFAULT_OUTPUT_ROOT / f"{candidate}_{paper}_performance_report.pdf"


def _validate_generated_pdf(path: Path) -> None:
    if not path.is_file() or path.stat().st_size < 1_000:
        raise ReportGenerationError("Generated PDF is missing or unexpectedly small.")
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ReportGenerationError("Generated PDF cannot be reopened.") from exc
    if not reader.pages:
        raise ReportGenerationError("Generated PDF contains no pages.")
    extracted = "".join((page.extract_text() or "") for page in reader.pages)
    if "PERFORMANCE REPORT" not in extracted.upper():
        raise ReportGenerationError("Generated PDF failed its content verification.")


def _p(
    value: Any,
    style: ParagraphStyle,
    *,
    already_escaped: bool = False,
) -> Paragraph:
    text = str(value) if already_escaped else _escape(value)
    return Paragraph(text.replace("\n", "<br/>"), style)


def _labelled_paragraph(
    label: str,
    text: str,
    styles: StyleSheet1,
) -> Paragraph:
    return _p(
        f"<b>{_escape(label)}:</b> {_escape(text)}",
        styles["Body"],
        already_escaped=True,
    )


def _bullet_paragraphs(
    items: Sequence[str],
    styles: StyleSheet1,
) -> list[Paragraph]:
    return [
        _p(f"- {_escape(item)}", styles["Bullet"], already_escaped=True)
        for item in items
    ]


def _escape(value: Any) -> str:
    return html.escape(_clean_text(value, "report text"), quote=False)


def _clean_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        if value is None:
            raise ReportGenerationError(f"{field} is required.")
        value = str(value)
    cleaned = _CONTROL_CHARACTER.sub("", value.translate(_DASH_TRANSLATION)).strip()
    if not cleaned:
        raise ReportGenerationError(f"{field} must not be blank.")
    if len(cleaned) > _MAX_TEXT_LENGTH:
        raise ReportGenerationError(
            f"{field} exceeds the {_MAX_TEXT_LENGTH}-character safety limit."
        )
    return cleaned


def _string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ReportGenerationError(f"{field} must be a JSON array.")
    if len(value) > _MAX_LIST_ITEMS:
        raise ReportGenerationError(f"{field} contains too many items.")
    output: list[str] = []
    for index, item in enumerate(value):
        cleaned = _clean_text(item, f"{field}[{index}]")
        if cleaned not in output:
            output.append(cleaned)
    return tuple(output)


def _first_text(*values: Any, default: str) -> str:
    result = _optional_first_text(*values)
    return result if result is not None else default


def _optional_first_text(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value.strip():
            return _clean_text(value, "metadata")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return _clean_text(str(value), "metadata")
    return None


def _as_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ReportGenerationError(f"{field} must be a JSON object.")
    return value


def _mark(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReportGenerationError(f"{field} must be numeric.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ReportGenerationError(f"{field} must be a finite non-negative number.")
    return number


def _format_mark(value: float) -> str:
    if math.isclose(value, round(value), abs_tol=_EPSILON):
        return str(int(round(value)))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _display_question_id(question_id: str) -> str:
    match = _QUESTION_NUMBER.fullmatch(question_id.strip())
    return match.group(1).strip() if match else question_id


def _grade_label(value: str) -> str:
    cleaned = _clean_text(value, "grade")
    return cleaned if cleaned.lower().startswith("grade ") else f"Grade {cleaned}"


def _join_nonempty(values: Sequence[str | None], separator: str) -> str:
    return separator.join(value for value in values if value)


def _natural_list(values: Sequence[str]) -> str:
    cleaned = [value.strip().rstrip(".") for value in values if value.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return ", ".join(cleaned[:-1]) + f", and {cleaned[-1]}"


def _filename_component(value: str) -> str:
    cleaned = _SAFE_FILENAME.sub("_", value.strip()).strip("._-")
    return cleaned[:80] or "report"


def _pdf_canvas_text(value: str) -> str:
    return _clean_text(value, "footer")[:120]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an examiner-style PDF from grading-result JSON."
    )
    parser.add_argument("input_json", help="Path to the grading report JSON file.")
    parser.add_argument(
        "--output",
        help=(
            "Destination PDF path. Defaults to "
            "output/pdf/<candidate>_<paper>_performance_report.pdf."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        output = generate_report_from_json(args.input_json, args.output)
    except ReportGenerationError as exc:
        print(f"Report generation failed: {exc}")
        return 1
    print(str(output))
    return 0


if __name__ == "__main__":  # pragma: no cover - command-line boundary
    raise SystemExit(main())


__all__ = [
    "ImprovementItem",
    "QuestionReport",
    "ReportData",
    "ReportGenerationError",
    "build_report_data",
    "generate_report_from_json",
    "main",
    "render_report_pdf",
]
