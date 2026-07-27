from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from pypdf import PdfReader

from backend.report_generator import (
    ReportGenerationError,
    build_report_data,
    generate_report_from_json,
    render_report_pdf,
)
from backend.tests.module_two_fixtures import grading_result_fixture


def report_envelope() -> dict:
    return {
        "student_profile": {
            "student_name": "Sana Student",
            "registration_number": "10001",
        },
        "exam": {
            "subject": "Physics",
            "exam_board": "Pearson Edexcel",
            "grade_level": "International GCSE (9-1)",
            "paper_title": "Physics 4PH1/1P, Paper 1P",
            "examination_series": "Summer 2023",
            "teacher_name": "Hamza",
            "class_section": "10-A",
            "grade_boundaries": {"9": 8, "8": 7, "7": 6},
            "question_topics": {
                "q-1": "Calculation and method",
                "q-2": "Graphing",
            },
        },
        "grading_result": grading_result_fixture(),
        "report_draft": {
            "overall_examiner_summary": [
                "This is a secure performance with clear working.",
                "The main loss came from one arithmetic transcription error.",
            ],
            "basis_of_assessment": (
                "The script was marked question by question against the "
                "supplied marking scheme."
            ),
            "question_details": [
                {
                    "question_id": "q-1",
                    "topic": "Calculation and method",
                    "improvement": "Check final arithmetic before moving on.",
                },
                {
                    "question_id": "q-2",
                    "topic": "Graphing",
                    "improvement": "Maintain this standard.",
                },
            ],
            "improvement_plan": [
                {
                    "priority": "1. Arithmetic checks",
                    "action": "Recalculate the final line of each numerical answer.",
                    "success_criterion": "Final values agree with the shown method.",
                }
            ],
            "revision_programme": {
                "Week 1": "Calculation checking and graph interpretation."
            },
            "final_assessment": (
                "Sana has demonstrated secure understanding and should now "
                "focus on final-answer accuracy."
            ),
            "references": [
                "Pearson Edexcel marking scheme.",
                "Candidate examination script.",
            ],
        },
    }


def test_build_report_data_maps_grading_json_and_derives_grade() -> None:
    data = build_report_data(report_envelope())

    assert data.candidate_name == "Sana Student"
    assert data.registration_number == "10001"
    assert data.awarded_marks == 7
    assert data.maximum_marks == 8
    assert data.percentage == pytest.approx(87.5)
    assert data.indicative_grade == "Grade 8"
    assert [question.topic for question in data.questions] == [
        "Calculation and method",
        "Graphing",
    ]
    assert data.questions[0].improvement == "Check final arithmetic before moving on."


def test_derived_improvement_plan_uses_complete_actions_and_short_labels() -> None:
    payload = report_envelope()
    payload.pop("report_draft")
    payload["grading_result"]["summary"]["improvements"] = [
        "Complete every required diagram and graph with labelled axes and accurate points."
    ]

    data = build_report_data(payload)

    assert data.improvement_plan[0].priority == "1. Focus area"
    assert data.improvement_plan[0].action == (
        "Complete every required diagram and graph with labelled axes and accurate points."
    )


def test_report_uses_topics_and_detailed_feedback_from_v11_grading_result() -> None:
    payload = report_envelope()
    payload.pop("report_draft")
    payload["exam"].pop("question_topics")

    data = build_report_data(payload)

    assert [question.topic for question in data.questions] == [
        "Calculation and method",
        "Graph construction",
    ]
    assert data.questions[0].examiner_comment.startswith(
        "The response selects the correct method"
    )
    assert data.questions[0].improvement.startswith(
        "Recalculate the final line"
    )
    assert data.questions[1].examiner_comment.count(".") >= 2


def test_render_report_pdf_creates_reopenable_structured_document(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "fatimah-report.pdf"

    rendered = render_report_pdf(build_report_data(report_envelope()), destination)

    assert rendered == destination.resolve()
    assert rendered.stat().st_size > 5_000
    reader = PdfReader(rendered)
    assert len(reader.pages) >= 4
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "PHYSICS EXAMINATION PERFORMANCE REPORT" in text
    assert "1. Overall Examiner Summary" in text
    assert "2. Detailed Question-by-Question Marking" in text
    assert "3. Recommended Improvement Plan" in text
    assert "Grade Interpretation" in text
    assert "Final Assessment" in text
    assert "Question 1 - Calculation and method" in text
    assert "7 / 8" in text


def test_generate_report_from_json_supports_envelope_and_escapes_markup(
    tmp_path: Path,
) -> None:
    payload = report_envelope()
    payload["student_profile"]["student_name"] = "Sana <b>Student</b>"
    input_path = tmp_path / "report.json"
    input_path.write_text(
        __import__("json").dumps(payload),
        encoding="utf-8",
    )

    output = generate_report_from_json(input_path, tmp_path / "output.pdf")

    text = "\n".join(
        page.extract_text() or "" for page in PdfReader(output).pages
    )
    assert "Sana <b>Student</b>" in text


def test_report_rejects_inconsistent_question_totals() -> None:
    payload = report_envelope()
    invalid = deepcopy(payload)
    invalid["grading_result"]["summary"]["awarded_marks"] = 8

    with pytest.raises(
        ReportGenerationError,
        match="Question awards do not equal the summary total",
    ):
        build_report_data(invalid)


def test_twelve_question_report_paginates_without_layout_failure(
    tmp_path: Path,
) -> None:
    questions = []
    awarded_total = 0
    maximum_total = 0
    for number in range(1, 13):
        awarded = 4 if number % 3 else 5
        maximum = 5
        awarded_total += awarded
        maximum_total += maximum
        questions.append(
            {
                "question_id": f"q-{number}",
                "awarded_marks": awarded,
                "maximum_marks": maximum,
                "criteria_results": [
                    {
                        "criterion_id": f"q-{number}-c1",
                        "awarded_marks": awarded,
                        "maximum_marks": maximum,
                        "evidence": (
                            "The response contains visible working and a final "
                            "answer supported by the submitted page evidence."
                        ),
                        "feedback": (
                            "Check the final step and connect each explanation "
                            "directly to the physical quantity named in the question."
                        ),
                        "confidence": "high",
                    }
                ],
                "feedback": (
                    "The response demonstrates a sound method and relevant subject "
                    "knowledge. The final explanation should make every causal "
                    "step explicit and retain the requested units."
                ),
                "flags": [],
            }
        )
    grading_result = {
        "schema_version": "1.0",
        "student_id": "student-12-question",
        "paper_number": "paper-12",
        "questions": questions,
        "summary": {
            "awarded_marks": awarded_total,
            "maximum_marks": maximum_total,
            "strengths": ["Clear working", "Relevant subject knowledge"],
            "improvements": ["Make causal links explicit", "Check final units"],
            "flags": [],
        },
        "provenance": {
            "model": "gpt-5.6-terra",
            "prompt_version": "grading-v2",
            "marking_scheme_version": "scheme-12",
        },
    }

    output = render_report_pdf(
        build_report_data(grading_result),
        tmp_path / "twelve-question-report.pdf",
    )

    reader = PdfReader(output)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert len(reader.pages) >= 6
    assert "Question 1 - Question response" in text
    assert "Question 12 - Question response" in text
