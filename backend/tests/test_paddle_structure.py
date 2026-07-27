from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from backend.models.paddle_structure import (
    NoEvidenceRegionsError,
    PPStructureExtractor,
    PaddleOutputValidationError,
)
from backend.models.pdf_to_image import PdfPage


class FakeArray:
    def __init__(self, value: Any) -> None:
        self.value = value

    def tolist(self) -> Any:
        return self.value


class ResultObject:
    def __init__(self, value: dict[str, Any]) -> None:
        self.json = value


class FakePipeline:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[str] = []

    def predict(self, *, input: str) -> list[Any]:
        self.calls.append(input)
        return [self.result]


def _page(tmp_path: Path, number: int = 1) -> PdfPage:
    image_path = tmp_path / f"page-{number}.png"
    image = Image.new("RGB", (200, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.text((14, 18), "1  Student method", fill="black")
    draw.rectangle((20, 60, 120, 105), outline="black", width=2)
    image.save(image_path)
    image.close()
    return PdfPage(
        page_number=number,
        image_path=str(image_path),
        width=200,
        height=120,
    )


def _result() -> dict[str, Any]:
    return {
        "res": {
            "layout_det_res": {
                "boxes": [
                    {
                        "label": "text",
                        "score": 0.96,
                        "coordinate": [10.2, 10.4, 180.1, 42.8],
                    },
                    {
                        "label": "chart",
                        "score": 0.82,
                        "coordinate": [18, 56, 130, 110],
                    },
                    {
                        "label": "header",
                        "score": 0.99,
                        "coordinate": [0, 0, 190, 8],
                    },
                ]
            },
            "overall_ocr_res": {
                "rec_texts": ["1 Student method"],
                "rec_scores": [0.91],
                "rec_boxes": [[12, 12, 175, 39]],
            },
        }
    }


def test_lazy_pipeline_normalizes_and_saves_traceable_artifacts(
    tmp_path: Path,
) -> None:
    pipeline = FakePipeline(ResultObject(_result()))
    factory_calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> FakePipeline:
        factory_calls.append(kwargs)
        return pipeline

    extractor = PPStructureExtractor(
        pipeline_factory=factory,
        padding_pixels=4,
        minimum_page_coverage=0,
    )
    assert factory_calls == []

    output = extractor.extract_pages([_page(tmp_path)], tmp_path / "out")
    second = extractor.extract_pages([_page(tmp_path, 2)], tmp_path / "out-2")

    assert len(factory_calls) == 1
    assert factory_calls[0]["layout_detection_model_name"] == (
        "PP-DocLayout_plus-L"
    )
    assert [region.region_type for region in output.regions] == [
        "text",
        "graph",
    ]
    assert output.regions[0].bounding_box == (6, 6, 185, 47)
    assert output.regions[0].ocr_text == "1 Student method"
    assert output.regions[0].layout_confidence == pytest.approx(0.96)
    assert output.regions[0].ocr_confidence == pytest.approx(0.91)
    assert output.regions[0].confidence == pytest.approx(0.91)
    assert output.regions[0].mapping_status == "unmapped"
    assert all(Path(region.image_path).is_file() for region in output.regions)
    assert len(second.regions) == 2

    manifest = json.loads(
        Path(output.page_manifests[0].json_path).read_text(encoding="utf-8")
    )
    assert manifest["processor"]["name"] == "PaddleOCR PP-StructureV3"
    assert manifest["page"]["page_number"] == 1
    assert len(manifest["evidence"]) == 2
    assert manifest["evidence"][0]["image_path"] is None
    assert manifest["ignored_blocks"][0]["ignored_reason"] == "page_chrome"


def test_accepts_array_like_values_and_unknown_labels(tmp_path: Path) -> None:
    result = {
        "layout_det_res": {
            "boxes": [
                {
                    "label": "sketch_region",
                    "score": 0.8,
                    "coordinate": FakeArray([[20, 20], [90, 20], [90, 80]]),
                }
            ]
        },
        "overall_ocr_res": {
            "rec_texts": [],
            "rec_scores": [],
            "rec_boxes": FakeArray([]),
        },
    }
    extraction = PPStructureExtractor(
        pipeline_factory=lambda **_: FakePipeline(result),
        minimum_page_coverage=0,
    ).extract_pages([_page(tmp_path)], tmp_path / "out")

    region = extraction.regions[0]
    assert region.region_type == "diagram"
    assert region.review_required is True
    assert "unknown_layout_label" in region.warnings


def test_ocr_line_outside_layout_is_retained_for_review(tmp_path: Path) -> None:
    result = {
        "layout_det_res": {
            "boxes": [
                {
                    "label": "figure",
                    "score": 0.9,
                    "coordinate": [20, 60, 120, 110],
                }
            ]
        },
        "overall_ocr_res": {
            "rec_texts": ["faint handwritten note"],
            "rec_scores": [0.65],
            "rec_boxes": [[10, 10, 150, 35]],
        },
    }
    extraction = PPStructureExtractor(
        pipeline_factory=lambda **_: FakePipeline(result),
        minimum_page_coverage=0,
    ).extract_pages([_page(tmp_path)], tmp_path / "out")

    assert [region.region_type for region in extraction.regions] == [
        "text",
        "diagram",
    ]
    assert extraction.regions[0].ocr_text == "faint handwritten note"
    assert extraction.regions[0].review_required is True
    assert "layout_box_missing" in extraction.regions[0].warnings


@pytest.mark.parametrize(
    "result",
    [
        {
            "overall_ocr_res": {
                "rec_texts": ["answer"],
                "rec_scores": [],
                "rec_boxes": [[1, 1, 10, 10]],
            }
        },
        {
            "layout_det_res": {
                "boxes": [
                    {
                        "label": "text",
                        "score": math.nan,
                        "coordinate": [1, 1, 10, 10],
                    }
                ]
            }
        },
        {
            "layout_det_res": {
                "boxes": [
                    {
                        "label": "text",
                        "score": 0.8,
                        "coordinate": [20, 20, 20, 30],
                    }
                ]
            }
        },
    ],
)
def test_malformed_paddle_output_fails_closed(
    tmp_path: Path,
    result: dict[str, Any],
) -> None:
    extractor = PPStructureExtractor(
        pipeline_factory=lambda **_: FakePipeline(result)
    )
    with pytest.raises(PaddleOutputValidationError):
        extractor.extract_pages([_page(tmp_path)], tmp_path / "out")


def test_no_meaningful_regions_has_no_full_page_fallback(tmp_path: Path) -> None:
    only_header = {
        "layout_det_res": {
            "boxes": [
                {
                    "label": "page_number",
                    "score": 0.99,
                    "coordinate": [5, 5, 20, 15],
                }
            ]
        }
    }
    extractor = PPStructureExtractor(
        pipeline_factory=lambda **_: FakePipeline(only_header)
    )
    with pytest.raises(NoEvidenceRegionsError):
        extractor.extract_pages([_page(tmp_path)], tmp_path / "out")
    assert not (tmp_path / "out" / "page").exists()
