from backend.models.marking_scheme_parser import MarkingSchemeParser


def _native_table(number: str, answer: str, marks: int) -> dict:
    return {
        "table_number": int(number),
        "bounding_box": [50, 100, 550, 220],
        "rows": [
            {
                "row_number": 1,
                "cells": [
                    {"text": "Question number"},
                    {"text": "Answer"},
                    {"text": "Notes"},
                    {"text": "Marks"},
                ],
            },
            {
                "row_number": 2,
                "cells": [
                    {"text": f"{number} (a)"},
                    {"text": answer},
                    {"text": "Allow equivalent"},
                    {"text": str(marks)},
                ],
            },
        ],
    }


def test_native_parser_partitions_multiple_questions_on_the_same_page() -> None:
    extraction = {
        "engine": "pymupdf-native",
        "model": None,
        "quality": {"usable": True},
        "pages": [
            {
                "page_number": 1,
                "image_path": "page-1.png",
                "text": (
                    "Pearson Edexcel International GCSE In Physics (4PH1) Paper 2PR\n"
                    "Mark Scheme\n"
                    "Total for Question 1 = 2 marks\n"
                    "Total for Question 2 = 3 marks"
                ),
                "lines": [],
                "tables": [
                    _native_table("1", "First expected response", 2),
                    _native_table("2", "Second expected response", 3),
                ],
            }
        ],
    }

    result = MarkingSchemeParser().parse("UPLOAD-1", extraction)

    assert result["total_questions"] == 2
    assert result["maximum_marks"] == 5
    assert result["validation"]["is_valid"] is True
    assert result["questions"][0]["expected_response"] == "First expected response"
    assert result["questions"][0]["marking_scheme"]["detected_row_marks_total"] == 2
    assert result["questions"][1]["expected_response"] == "Second expected response"
    assert result["questions"][1]["marking_scheme"]["detected_row_marks_total"] == 3


def test_parser_links_questions_criteria_and_marks() -> None:
    raw_ocr = {
        "engine": "trocr",
        "model": "test-model",
        "pages": [
            {
                "page_number": 1,
                "lines": [
                    {"line_number": 1, "text": "1 Calculate the value [2]", "bounding_box": [1, 2, 3, 4]},
                    {"line_number": 2, "text": "Shows the substitution M1", "bounding_box": [1, 5, 3, 8]},
                    {"line_number": 3, "text": "1(a) Draw a labelled graph [3]", "bounding_box": [1, 9, 3, 12]},
                ],
            }
        ],
    }

    result = MarkingSchemeParser().parse("MATH-01", raw_ocr)

    assert result["paper_number"] == "MATH-01"
    assert len(result["questions"]) == 2
    assert result["questions"][0]["maximum_marks"] == 2
    assert result["questions"][1]["parent_question_id"] == "q-1"
    assert result["questions"][0]["criteria"][1]["marks"] == 1
    assert result["validation"]["is_valid"] is False
    assert "layout/table-aware ocr" in result["validation"]["warnings"][0].lower()
