"""Strict grading-result contract and deterministic validation.

Structured output constrains model generation, but it is not the authority for
marks.  ``validate_grading_result`` independently checks identities, exact
marking-scheme membership, ranges, and arithmetic before a result may be
persisted.
"""

from __future__ import annotations

import math
import re
from copy import deepcopy
from decimal import Decimal
from typing import Any


class GradingResultValidationError(ValueError):
    """Raised when model output is unsafe or inconsistent with the scheme."""


_CONFIDENCE_VALUES = ("high", "medium", "low")
_FORMAT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


GRADING_RESULT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "student_id",
        "paper_number",
        "questions",
        "summary",
        "provenance",
    ],
    "properties": {
        "schema_version": {"type": "string", "enum": ["1.1"]},
        "student_id": {"type": "string"},
        "paper_number": {"type": "string"},
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "question_id",
                    "topic",
                    "awarded_marks",
                    "maximum_marks",
                    "criteria_results",
                    "feedback",
                    "improvement",
                    "flags",
                ],
                "properties": {
                    "question_id": {"type": "string"},
                    "topic": {
                        "type": "string",
                        "description": (
                            "A concise, specific curriculum topic for this question, "
                            "not a generic label such as Question response."
                        ),
                    },
                    "awarded_marks": {"type": "number"},
                    "maximum_marks": {"type": "number"},
                    "criteria_results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "criterion_id",
                                "awarded_marks",
                                "maximum_marks",
                                "evidence",
                                "feedback",
                                "confidence",
                            ],
                            "properties": {
                                "criterion_id": {"type": "string"},
                                "awarded_marks": {"type": "number"},
                                "maximum_marks": {"type": "number"},
                                "evidence": {"type": "string"},
                                "feedback": {"type": "string"},
                                "confidence": {
                                    "type": "string",
                                    "enum": list(_CONFIDENCE_VALUES),
                                },
                            },
                        },
                    },
                    "feedback": {
                        "type": "string",
                        "description": (
                            "A detailed evidence-based examiner comment explaining "
                            "what was done well, what was missing or incorrect, and "
                            "how those points produced the awarded mark."
                        ),
                    },
                    "improvement": {
                        "type": "string",
                        "description": (
                            "Specific, actionable next steps for improving this "
                            "question response; avoid generic boilerplate."
                        ),
                    },
                    "flags": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
            },
        },
        "summary": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "awarded_marks",
                "maximum_marks",
                "strengths",
                "improvements",
                "flags",
            ],
            "properties": {
                "awarded_marks": {"type": "number"},
                "maximum_marks": {"type": "number"},
                "strengths": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "improvements": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "flags": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
        },
        "provenance": {
            "type": "object",
            "additionalProperties": False,
            "required": ["model", "prompt_version", "marking_scheme_version"],
            "properties": {
                "model": {"type": "string"},
                "prompt_version": {"type": "string"},
                "marking_scheme_version": {"type": "string"},
            },
        },
    },
}

# Stored schema 1.0 results remain renderable, but all new grading requests use
# schema 1.1 so topic and improvement are guaranteed by structured output.
LEGACY_GRADING_RESULT_JSON_SCHEMA = deepcopy(GRADING_RESULT_JSON_SCHEMA)
LEGACY_GRADING_RESULT_JSON_SCHEMA["properties"]["schema_version"]["enum"] = ["1.0"]
_legacy_question_schema = LEGACY_GRADING_RESULT_JSON_SCHEMA["properties"]["questions"][
    "items"
]
_legacy_question_schema["required"].remove("topic")
_legacy_question_schema["required"].remove("improvement")
_legacy_question_schema["properties"].pop("topic")
_legacy_question_schema["properties"].pop("improvement")

# A concise compatibility alias for callers that do not include "JSON" in the
# constant name.
GRADING_RESULT_SCHEMA = GRADING_RESULT_JSON_SCHEMA


def grading_result_text_format(name: str = "grading_result") -> dict[str, Any]:
    """Return the OpenAI Responses ``text.format`` strict-schema object."""

    if not isinstance(name, str) or not _FORMAT_NAME_PATTERN.fullmatch(name):
        raise ValueError("Structured-output format name is invalid.")
    return {
        "type": "json_schema",
        "name": name,
        "strict": True,
        "schema": deepcopy(GRADING_RESULT_JSON_SCHEMA),
    }


def _error(path: str, message: str) -> None:
    raise GradingResultValidationError(f"{path}: {message}")


def _object(
    value: Any,
    path: str,
    *,
    required: set[str],
) -> dict[str, Any]:
    if not isinstance(value, dict):
        _error(path, "must be a JSON object")
    actual = set(value)
    missing = sorted(required - actual)
    unexpected = sorted(actual - required)
    if missing:
        _error(path, f"missing required fields: {', '.join(missing)}")
    if unexpected:
        _error(path, f"contains unexpected fields: {', '.join(unexpected)}")
    return value


def _array(value: Any, path: str, *, maximum_items: int = 10_000) -> list[Any]:
    if not isinstance(value, list):
        _error(path, "must be a JSON array")
    if len(value) > maximum_items:
        _error(path, f"contains more than {maximum_items} items")
    return value


def _text(
    value: Any,
    path: str,
    *,
    maximum_length: int,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        _error(path, "must be a string")
    if "\x00" in value:
        _error(path, "contains a disallowed control character")
    if len(value) > maximum_length:
        _error(path, f"exceeds the {maximum_length}-character limit")
    if not allow_empty and not value.strip():
        _error(path, "must not be empty")
    return value


def _mark(value: Any, path: str) -> Decimal:
    # bool is an int subclass and must be rejected explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _error(path, "must be a JSON number, not a boolean or string")
    if not math.isfinite(value):
        _error(path, "must be finite")
    mark = Decimal(str(value))
    if mark < 0:
        _error(path, "must not be negative")
    return mark


def _string_list(
    value: Any,
    path: str,
    *,
    maximum_items: int,
    item_maximum_length: int,
) -> list[str]:
    result = _array(value, path, maximum_items=maximum_items)
    for index, item in enumerate(result):
        _text(
            item,
            f"{path}[{index}]",
            maximum_length=item_maximum_length,
        )
    return result


def _scheme_questions(marking_scheme: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(marking_scheme, dict):
        _error("marking_scheme", "must be a JSON object")
    raw_questions = marking_scheme.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        _error("marking_scheme.questions", "must contain at least one question")

    units: list[dict[str, Any]] = []

    def visit(question: Any, path: str) -> None:
        if not isinstance(question, dict):
            _error(path, "must be a JSON object")
        subquestions = question.get("subquestions", [])
        if subquestions is None:
            subquestions = []
        if not isinstance(subquestions, list):
            _error(f"{path}.subquestions", "must be a JSON array")

        criteria = question.get("criteria", [])
        if criteria is None:
            criteria = []
        if not isinstance(criteria, list):
            _error(f"{path}.criteria", "must be a JSON array")

        # A container-only parent is not an independently graded result. Any
        # node with its own criteria, or a leaf node, is a grading unit.
        if criteria or not subquestions:
            units.append(question)
        for index, child in enumerate(subquestions):
            visit(child, f"{path}.subquestions[{index}]")

    for index, question in enumerate(raw_questions):
        visit(question, f"marking_scheme.questions[{index}]")

    if not units:
        _error("marking_scheme.questions", "does not contain a gradable question")
    return units


def _prepare_scheme(
    marking_scheme: dict[str, Any],
    *,
    expected_paper_number: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], Decimal]:
    scheme_paper = marking_scheme.get("paper_number")
    if scheme_paper != expected_paper_number:
        _error(
            "marking_scheme.paper_number",
            "does not match the queued paper number",
        )

    units = _scheme_questions(marking_scheme)
    by_id: dict[str, dict[str, Any]] = {}
    paper_total_from_questions = Decimal(0)

    for question_index, question in enumerate(units):
        path = f"marking_scheme.questions[{question_index}]"
        question_id = _text(
            question.get("question_id"),
            f"{path}.question_id",
            maximum_length=200,
        )
        if question_id in by_id:
            _error(f"{path}.question_id", "duplicates another question identifier")

        question_maximum = _mark(
            question.get("maximum_marks"),
            f"{path}.maximum_marks",
        )
        criteria = question.get("criteria")
        if not isinstance(criteria, list) or not criteria:
            _error(f"{path}.criteria", "must contain at least one marked criterion")

        criteria_by_id: dict[str, dict[str, Any]] = {}
        criterion_total = Decimal(0)
        for criterion_index, criterion in enumerate(criteria):
            criterion_path = f"{path}.criteria[{criterion_index}]"
            if not isinstance(criterion, dict):
                _error(criterion_path, "must be a JSON object")
            criterion_id = _text(
                criterion.get("criterion_id"),
                f"{criterion_path}.criterion_id",
                maximum_length=200,
            )
            if criterion_id in criteria_by_id:
                _error(
                    f"{criterion_path}.criterion_id",
                    "duplicates another criterion identifier in this question",
                )
            criterion_maximum = _mark(
                criterion.get("marks"),
                f"{criterion_path}.marks",
            )
            criteria_by_id[criterion_id] = {
                "maximum": criterion_maximum,
                "raw": criterion,
            }
            criterion_total += criterion_maximum

        if criterion_total != question_maximum:
            _error(
                f"{path}.criteria",
                "criterion maxima do not sum to the question maximum; "
                "the marking scheme is not safe for automatic grading",
            )

        by_id[question_id] = {
            "maximum": question_maximum,
            "criteria": criteria_by_id,
            "criterion_order": list(criteria_by_id),
            "raw": question,
        }
        paper_total_from_questions += question_maximum

    scheme_paper_maximum = _mark(
        marking_scheme.get("maximum_marks"),
        "marking_scheme.maximum_marks",
    )
    if paper_total_from_questions != scheme_paper_maximum:
        _error(
            "marking_scheme.maximum_marks",
            "does not equal the sum of gradable question maxima",
        )
    return units, by_id, scheme_paper_maximum


def validate_grading_result(
    payload: dict[str, Any],
    *,
    marking_scheme: dict[str, Any],
    expected_student_id: str,
    expected_paper_number: str,
    expected_model: str | None = None,
    expected_prompt_version: str | None = None,
    expected_marking_scheme_version: str | None = None,
) -> dict[str, Any]:
    """Validate untrusted model JSON against one exact queued grading job.

    A deep copy is returned so callers can safely persist the validated value
    without sharing mutable state with the decoder or test fixture.
    """

    if not isinstance(expected_student_id, str) or not expected_student_id:
        raise ValueError("expected_student_id must be a non-empty string")
    if not isinstance(expected_paper_number, str) or not expected_paper_number:
        raise ValueError("expected_paper_number must be a non-empty string")

    result = deepcopy(payload)
    root = _object(
        result,
        "$",
        required={
            "schema_version",
            "student_id",
            "paper_number",
            "questions",
            "summary",
            "provenance",
        },
    )
    if root["schema_version"] != "1.1":
        _error("$.schema_version", 'must equal "1.1"')

    student_id = _text(root["student_id"], "$.student_id", maximum_length=200)
    if student_id != expected_student_id:
        _error("$.student_id", "does not match the queued student")
    paper_number = _text(root["paper_number"], "$.paper_number", maximum_length=128)
    if paper_number != expected_paper_number:
        _error("$.paper_number", "does not match the queued paper")

    _, scheme_by_id, paper_maximum = _prepare_scheme(
        marking_scheme,
        expected_paper_number=expected_paper_number,
    )
    expected_question_order = list(scheme_by_id)
    questions = _array(
        root["questions"],
        "$.questions",
        maximum_items=len(expected_question_order),
    )
    if len(questions) != len(expected_question_order):
        _error(
            "$.questions",
            "must contain every marking-scheme question exactly once",
        )

    awarded_paper_total = Decimal(0)
    observed_question_order: list[str] = []
    for question_index, raw_question in enumerate(questions):
        path = f"$.questions[{question_index}]"
        question = _object(
            raw_question,
            path,
            required={
                "question_id",
                "topic",
                "awarded_marks",
                "maximum_marks",
                "criteria_results",
                "feedback",
                "improvement",
                "flags",
            },
        )
        question_id = _text(
            question["question_id"],
            f"{path}.question_id",
            maximum_length=200,
        )
        observed_question_order.append(question_id)
        scheme_question = scheme_by_id.get(question_id)
        if scheme_question is None:
            _error(f"{path}.question_id", "is not present in the marking scheme")

        question_maximum = _mark(
            question["maximum_marks"],
            f"{path}.maximum_marks",
        )
        if question_maximum != scheme_question["maximum"]:
            _error(
                f"{path}.maximum_marks",
                "does not match the marking-scheme maximum",
            )
        question_awarded = _mark(
            question["awarded_marks"],
            f"{path}.awarded_marks",
        )
        if question_awarded > question_maximum:
            _error(f"{path}.awarded_marks", "exceeds the question maximum")

        expected_criterion_order = scheme_question["criterion_order"]
        criteria_results = _array(
            question["criteria_results"],
            f"{path}.criteria_results",
            maximum_items=len(expected_criterion_order),
        )
        if len(criteria_results) != len(expected_criterion_order):
            _error(
                f"{path}.criteria_results",
                "must contain every marking-scheme criterion exactly once",
            )

        observed_criterion_order: list[str] = []
        criterion_awarded_total = Decimal(0)
        for criterion_index, raw_criterion in enumerate(criteria_results):
            criterion_path = f"{path}.criteria_results[{criterion_index}]"
            criterion = _object(
                raw_criterion,
                criterion_path,
                required={
                    "criterion_id",
                    "awarded_marks",
                    "maximum_marks",
                    "evidence",
                    "feedback",
                    "confidence",
                },
            )
            criterion_id = _text(
                criterion["criterion_id"],
                f"{criterion_path}.criterion_id",
                maximum_length=200,
            )
            observed_criterion_order.append(criterion_id)
            scheme_criterion = scheme_question["criteria"].get(criterion_id)
            if scheme_criterion is None:
                _error(
                    f"{criterion_path}.criterion_id",
                    "is not present under this marking-scheme question",
                )

            criterion_maximum = _mark(
                criterion["maximum_marks"],
                f"{criterion_path}.maximum_marks",
            )
            if criterion_maximum != scheme_criterion["maximum"]:
                _error(
                    f"{criterion_path}.maximum_marks",
                    "does not match the marking-scheme maximum",
                )
            criterion_awarded = _mark(
                criterion["awarded_marks"],
                f"{criterion_path}.awarded_marks",
            )
            if criterion_awarded > criterion_maximum:
                _error(
                    f"{criterion_path}.awarded_marks",
                    "exceeds the criterion maximum",
                )
            _text(
                criterion["evidence"],
                f"{criterion_path}.evidence",
                maximum_length=4_000,
            )
            _text(
                criterion["feedback"],
                f"{criterion_path}.feedback",
                maximum_length=4_000,
            )
            confidence = _text(
                criterion["confidence"],
                f"{criterion_path}.confidence",
                maximum_length=10,
            )
            if confidence not in _CONFIDENCE_VALUES:
                _error(
                    f"{criterion_path}.confidence",
                    'must be exactly "high", "medium", or "low"',
                )
            criterion_awarded_total += criterion_awarded

        if observed_criterion_order != expected_criterion_order:
            _error(
                f"{path}.criteria_results",
                "criterion identifiers are missing, duplicated, unknown, or out of order",
            )
        if criterion_awarded_total != question_awarded:
            _error(
                f"{path}.awarded_marks",
                "does not equal the sum of criterion awards",
            )
        _text(question["topic"], f"{path}.topic", maximum_length=200)
        _text(question["feedback"], f"{path}.feedback", maximum_length=4_000)
        _text(
            question["improvement"],
            f"{path}.improvement",
            maximum_length=4_000,
        )
        _string_list(
            question["flags"],
            f"{path}.flags",
            maximum_items=100,
            item_maximum_length=500,
        )
        awarded_paper_total += question_awarded

    if observed_question_order != expected_question_order:
        _error(
            "$.questions",
            "question identifiers are missing, duplicated, unknown, or out of order",
        )

    summary = _object(
        root["summary"],
        "$.summary",
        required={
            "awarded_marks",
            "maximum_marks",
            "strengths",
            "improvements",
            "flags",
        },
    )
    summary_awarded = _mark(summary["awarded_marks"], "$.summary.awarded_marks")
    if summary_awarded != awarded_paper_total:
        _error(
            "$.summary.awarded_marks",
            "does not equal the sum of question awards",
        )
    summary_maximum = _mark(summary["maximum_marks"], "$.summary.maximum_marks")
    if summary_maximum != paper_maximum:
        _error(
            "$.summary.maximum_marks",
            "does not match the marking-scheme paper maximum",
        )
    if summary_awarded > summary_maximum:
        _error("$.summary.awarded_marks", "exceeds the paper maximum")
    _string_list(
        summary["strengths"],
        "$.summary.strengths",
        maximum_items=100,
        item_maximum_length=1_000,
    )
    _string_list(
        summary["improvements"],
        "$.summary.improvements",
        maximum_items=100,
        item_maximum_length=1_000,
    )
    _string_list(
        summary["flags"],
        "$.summary.flags",
        maximum_items=100,
        item_maximum_length=500,
    )

    provenance = _object(
        root["provenance"],
        "$.provenance",
        required={"model", "prompt_version", "marking_scheme_version"},
    )
    provenance_model = _text(
        provenance["model"],
        "$.provenance.model",
        maximum_length=200,
    )
    provenance_prompt = _text(
        provenance["prompt_version"],
        "$.provenance.prompt_version",
        maximum_length=100,
    )
    provenance_scheme = _text(
        provenance["marking_scheme_version"],
        "$.provenance.marking_scheme_version",
        maximum_length=200,
    )
    expected_values = (
        ("$.provenance.model", provenance_model, expected_model),
        (
            "$.provenance.prompt_version",
            provenance_prompt,
            expected_prompt_version,
        ),
        (
            "$.provenance.marking_scheme_version",
            provenance_scheme,
            expected_marking_scheme_version,
        ),
    )
    for path, actual, expected in expected_values:
        if expected is not None and actual != expected:
            _error(path, "does not match the queued grading job")

    return result


__all__ = [
    "GRADING_RESULT_JSON_SCHEMA",
    "GRADING_RESULT_SCHEMA",
    "GradingResultValidationError",
    "grading_result_text_format",
    "validate_grading_result",
]
