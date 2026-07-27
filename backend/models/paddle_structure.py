"""PaddleOCR PP-StructureV3 extraction for student examination scripts.

The heavyweight Paddle runtime and model files are loaded lazily inside the
worker process.  Importing the API, running migrations, and executing offline
tests therefore do not require PaddleOCR or network access.

PP-Structure identifies document layout; it does not prove that a text block
is a student's answer rather than printed question text.  This adapter uses
truthful ``text``, ``graph``, and ``diagram`` artifact labels and preserves
the original crop pixels as the authoritative grading evidence.  OCR text is
stored only as an untrusted, advisory transcription.
"""

from __future__ import annotations

import json
import math
import os

# Bypass PaddlePaddle 3.0b / OneDNN CPU crash on Windows
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .pdf_to_image import PdfPage


EVIDENCE_REGION_TYPES: tuple[str, ...] = ("text", "graph", "diagram")
_TEXT_LABELS = {
    "abstract",
    "algorithm",
    "answer",
    "content",
    "doc_title",
    "equation",
    "formula",
    "footnote",
    "list",
    "paragraph",
    "paragraph_title",
    "reference",
    "text",
    "title",
}
_GRAPH_LABELS = {"chart", "graph", "plot"}
_DIAGRAM_LABELS = {
    "figure",
    "image",
    "illustration",
    "table",
}
_IGNORED_CHROME_LABELS = {
    "footer",
    "footer_image",
    "header",
    "header_image",
    "page_number",
}
_MAX_JSON_DEPTH = 12
_MAX_JSON_ITEMS = 50_000
_MAX_OCR_TEXT_LENGTH = 20_000


class PaddleStructureError(RuntimeError):
    """Base class for safe PP-Structure preprocessing failures."""


class PaddleRuntimeUnavailableError(PaddleStructureError):
    """Raised when PaddleOCR/PP-StructureV3 is not installed."""


class PaddleModelUnavailableError(PaddleStructureError):
    """Raised when the configured PP-Structure model cannot be initialized."""


class PaddleInferenceError(PaddleStructureError):
    """Raised when inference fails for a rendered page."""


class PaddleOutputValidationError(PaddleStructureError):
    """Raised when Paddle returns malformed or unsafe output."""


class NoEvidenceRegionsError(PaddleStructureError):
    """Raised instead of silently forwarding blank or full pages."""


@dataclass(frozen=True, slots=True)
class PaddleRegion:
    """One traceable semantic crop from a rendered examination page."""

    page_number: int
    order: int
    region_type: str
    bounding_box: tuple[int, int, int, int]
    confidence: float | None
    image_path: str
    source_label: str
    ocr_text: str | None = None
    layout_confidence: float | None = None
    ocr_confidence: float | None = None
    question_id: str | None = None
    mapping_status: str = "unmapped"
    review_required: bool = False
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["bounding_box"] = list(self.bounding_box)
        payload["warnings"] = list(self.warnings)
        return payload


@dataclass(frozen=True, slots=True)
class PaddlePageManifest:
    """Normalized, bounded OCR/layout output written beside the crops."""

    page_number: int
    json_path: str
    evidence_count: int
    ignored_block_count: int
    review_required: bool
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["warnings"] = list(self.warnings)
        return payload


@dataclass(frozen=True, slots=True)
class PaddleExtraction:
    """Complete output of PP-Structure preprocessing for one submission."""

    regions: tuple[PaddleRegion, ...]
    page_manifests: tuple[PaddlePageManifest, ...]

    @property
    def review_required(self) -> bool:
        return any(region.review_required for region in self.regions) or any(
            page.review_required for page in self.page_manifests
        )


class PPStructureExtractor:
    """Run PP-StructureV3 and save deterministic evidence crops and OCR JSON."""

    def __init__(
        self,
        *,
        layout_model_name: str = "PP-DocLayout_plus-L",
        text_recognition_model_name: str = "en_PP-OCRv5_mobile_rec",
        language: str = "en",
        device: str = "cpu",
        engine: str = "paddle_static",
        minimum_layout_confidence: float = 0.10,
        review_confidence: float = 0.35,
        padding_pixels: int = 12,
        minimum_page_coverage: float = 0.002,
        pipeline_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not layout_model_name.strip():
            raise ValueError("layout_model_name is required")
        if not text_recognition_model_name.strip():
            raise ValueError("text_recognition_model_name is required")
        if not language.strip():
            raise ValueError("language is required")
        if not device.strip():
            raise ValueError("device is required")
        if not engine.strip():
            raise ValueError("engine is required")
        if not 0 <= minimum_layout_confidence <= 1:
            raise ValueError(
                "minimum_layout_confidence must be between 0 and 1"
            )
        if not 0 < review_confidence <= 1:
            raise ValueError("review_confidence must be greater than 0 and at most 1")
        if minimum_layout_confidence > review_confidence:
            raise ValueError(
                "minimum_layout_confidence cannot exceed review_confidence"
            )
        if padding_pixels < 0 or padding_pixels > 500:
            raise ValueError("padding_pixels must be between 0 and 500")
        if not 0 <= minimum_page_coverage <= 1:
            raise ValueError("minimum_page_coverage must be between 0 and 1")

        self.layout_model_name = layout_model_name
        self.text_recognition_model_name = text_recognition_model_name
        self.language = language
        self.device = device
        self.engine = engine
        self.minimum_layout_confidence = minimum_layout_confidence
        self.review_confidence = review_confidence
        self.padding_pixels = padding_pixels
        self.minimum_page_coverage = minimum_page_coverage
        self._pipeline_factory = pipeline_factory
        self._pipeline: Any | None = None

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        factory = self._pipeline_factory
        if factory is None:
            try:
                from paddleocr import PPStructureV3
            except ImportError as exc:  # pragma: no cover - optional runtime
                raise PaddleRuntimeUnavailableError(
                    "PaddleOCR with the doc-parser extra is required for "
                    "PP-StructureV3 preprocessing."
                ) from exc
            factory = PPStructureV3

        options = {
            "layout_detection_model_name": self.layout_model_name,
            "text_recognition_model_name": self.text_recognition_model_name,
            "lang": self.language,
            "device": self.device,
            "engine": self.engine,
            # Keep all output coordinates in the rendered page coordinate space.
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            # The layout detector still locates these regions; the vision model
            # grades their original pixels without lossy semantic conversion.
            "use_seal_recognition": False,
            "use_table_recognition": False,
            "use_formula_recognition": False,
            "use_chart_recognition": False,
            "use_region_detection": True,
            "format_block_content": False,
            "text_rec_score_thresh": 0.0,
        }
        try:
            self._pipeline = factory(**options)
        except PaddleStructureError:
            raise
        except Exception as exc:  # pragma: no cover - model/runtime dependent
            raise PaddleModelUnavailableError(
                "The configured PP-StructureV3 models could not be initialized. "
                "Verify the Paddle installation and configured model names."
            ) from exc
        return self._pipeline

    def extract_pages(
        self,
        pages: Sequence[PdfPage | Mapping[str, Any]],
        output_directory: Path,
    ) -> PaddleExtraction:
        """Extract all meaningful evidence without a silent full-page fallback."""

        if not pages:
            raise PaddleOutputValidationError(
                "At least one rendered page is required."
            )
        output_root = Path(output_directory).resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        pipeline = self._load_pipeline()
        normalized_pages = sorted(
            (_normalise_page(page) for page in pages),
            key=lambda page: page.page_number,
        )
        seen_pages: set[int] = set()
        all_regions: list[PaddleRegion] = []
        manifests: list[PaddlePageManifest] = []

        for page in normalized_pages:
            if page.page_number in seen_pages:
                raise PaddleOutputValidationError(
                    f"Duplicate rendered page number: {page.page_number}."
                )
            seen_pages.add(page.page_number)
            page_path = Path(page.image_path)
            if not page_path.is_file():
                raise PaddleOutputValidationError(
                    f"Rendered page {page.page_number} is missing."
                )

            raw_result = self._predict_page(pipeline, page_path)
            normalized_result = _result_json(raw_result)
            blocks, ignored_blocks, page_warnings = self._normalise_blocks(
                normalized_result,
                page=page,
            )
            regions, page_review = self._save_page_crops(
                page=page,
                blocks=blocks,
                output_root=output_root,
                page_warnings=page_warnings,
            )
            manifest_path = self._write_page_manifest(
                output_root=output_root,
                page=page,
                normalized_result=normalized_result,
                blocks=blocks,
                ignored_blocks=ignored_blocks,
                regions=regions,
                page_warnings=page_warnings,
                page_review=page_review,
            )
            all_regions.extend(regions)
            manifests.append(
                PaddlePageManifest(
                    page_number=page.page_number,
                    json_path=str(manifest_path),
                    evidence_count=len(regions),
                    ignored_block_count=len(ignored_blocks),
                    review_required=page_review,
                    warnings=tuple(page_warnings),
                )
            )

        if not all_regions:
            raise NoEvidenceRegionsError(
                "PP-StructureV3 found no text, graph, or diagram evidence. "
                "Full-page fallback is disabled; this submission requires "
                "manual inspection."
            )
        return PaddleExtraction(
            regions=tuple(all_regions),
            page_manifests=tuple(manifests),
        )

    @staticmethod
    def _predict_page(pipeline: Any, image_path: Path) -> Any:
        try:
            produced = pipeline.predict(input=str(image_path))
            if isinstance(produced, Mapping) or hasattr(produced, "json"):
                results = [produced]
            elif isinstance(produced, Iterable) and not isinstance(
                produced, (str, bytes, bytearray)
            ):
                results = list(produced)
            else:
                raise PaddleOutputValidationError(
                    "PP-StructureV3 returned a non-iterable result."
                )
        except PaddleOutputValidationError:
            raise
        except Exception as exc:  # pragma: no cover - runtime dependent
            raise PaddleInferenceError(
                f"PP-StructureV3 inference failed for {image_path.name}."
            ) from exc
        if len(results) != 1:
            raise PaddleOutputValidationError(
                "PP-StructureV3 must return exactly one result per page."
            )
        return results[0]

    def _normalise_blocks(
        self,
        result: Mapping[str, Any],
        *,
        page: PdfPage,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        layout = _layout_blocks(result, page=page)
        parsing = _parsing_blocks(result, page=page)
        ocr_lines = _ocr_lines(result, page=page)
        warnings: list[str] = []

        candidates: list[dict[str, Any]] = []
        matched_layout_indexes: set[int] = set()
        if parsing:
            for parsed in parsing:
                layout_index, matched = _best_layout_match(parsed, layout)
                if layout_index is not None:
                    matched_layout_indexes.add(layout_index)
                overlapping_ocr = [
                    line
                    for line in ocr_lines
                    if _overlap_fraction(line["bbox"], parsed["bbox"]) >= 0.45
                ]
                text = _bounded_text(
                    parsed.get("text")
                    or "\n".join(
                        str(line.get("text") or "") for line in overlapping_ocr
                    )
                )
                ocr_confidence = _minimum_confidence(overlapping_ocr)
                candidates.append(
                    {
                        **parsed,
                        "text": text,
                        "layout_confidence": (
                            matched.get("confidence") if matched else None
                        ),
                        "ocr_confidence": ocr_confidence,
                        "source": "parsing_res_list",
                    }
                )
            # Preserve meaningful layout regions omitted by the parsing list,
            # particularly charts and figures.
            candidates.extend(
                {
                    **block,
                    "text": _bounded_text(block.get("text")),
                    "layout_confidence": block.get("confidence"),
                    "ocr_confidence": None,
                    "source": "layout_det_res",
                }
                for index, block in enumerate(layout)
                if index not in matched_layout_indexes
            )
        elif layout:
            for block in layout:
                overlapping_ocr = [
                    line
                    for line in ocr_lines
                    if _overlap_fraction(line["bbox"], block["bbox"]) >= 0.45
                ]
                candidates.append(
                    {
                        **block,
                        "text": _bounded_text(
                            "\n".join(
                                str(line.get("text") or "")
                                for line in overlapping_ocr
                            )
                        ),
                        "layout_confidence": block.get("confidence"),
                        "ocr_confidence": _minimum_confidence(overlapping_ocr),
                        "source": "layout_det_res",
                    }
                )
        else:
            warnings.append("layout_blocks_missing")
            candidates.extend(
                {
                    "label": "text",
                    "bbox": line["bbox"],
                    "text": _bounded_text(line.get("text")),
                    "layout_confidence": None,
                    "ocr_confidence": line.get("confidence"),
                    "source": "overall_ocr_res",
                    "warnings": ["layout_box_missing"],
                }
                for line in ocr_lines
            )

        if layout or parsing:
            for line in ocr_lines:
                if any(
                    _overlap_fraction(line["bbox"], candidate["bbox"]) >= 0.45
                    for candidate in candidates
                ):
                    continue
                candidates.append(
                    {
                        "label": "text",
                        "bbox": line["bbox"],
                        "text": _bounded_text(line.get("text")),
                        "layout_confidence": None,
                        "ocr_confidence": line.get("confidence"),
                        "source": "overall_ocr_res",
                        "warnings": ["layout_box_missing"],
                    }
                )

        evidence: list[dict[str, Any]] = []
        ignored: list[dict[str, Any]] = []
        for candidate in candidates:
            source_label = _normalise_label(candidate.get("label"))
            region_type, unknown_label = _canonical_region_type(
                source_label,
                has_text=bool(str(candidate.get("text") or "").strip()),
            )
            candidate_warnings = list(candidate.get("warnings") or [])
            if unknown_label:
                candidate_warnings.append("unknown_layout_label")
            candidate["source_label"] = source_label
            candidate["warnings"] = sorted(set(candidate_warnings))
            if source_label in _IGNORED_CHROME_LABELS:
                candidate["ignored_reason"] = "page_chrome"
                ignored.append(candidate)
                continue
            candidate["region_type"] = region_type
            layout_confidence = _optional_score(
                candidate.get("layout_confidence"),
                "layout confidence",
            )
            if (
                layout_confidence is not None
                and layout_confidence < self.minimum_layout_confidence
            ):
                candidate["ignored_reason"] = "below_minimum_layout_confidence"
                ignored.append(candidate)
                continue
            candidate["layout_confidence"] = layout_confidence
            candidate["ocr_confidence"] = _optional_score(
                candidate.get("ocr_confidence"),
                "OCR confidence",
            )
            evidence.append(candidate)

        evidence.sort(
            key=lambda block: (
                block["bbox"][1],
                block["bbox"][0],
                block["bbox"][3],
                block["bbox"][2],
                block["region_type"],
                block["source_label"],
            )
        )
        return evidence, ignored, warnings

    def _save_page_crops(
        self,
        *,
        page: PdfPage,
        blocks: Sequence[Mapping[str, Any]],
        output_root: Path,
        page_warnings: list[str],
    ) -> tuple[list[PaddleRegion], bool]:
        try:
            from PIL import Image
        except ImportError as exc:  # pragma: no cover - declared dependency
            raise PaddleRuntimeUnavailableError(
                "Pillow is required to save PP-Structure evidence crops."
            ) from exc

        evidence_area = sum(
            _box_area(block["bbox"]) for block in blocks
        )
        page_area = max(1, page.width * page.height)
        coverage = min(1.0, evidence_area / page_area)
        page_review = bool(blocks) and coverage < self.minimum_page_coverage
        if page_review:
            page_warnings.append("low_evidence_coverage")

        regions: list[PaddleRegion] = []
        try:
            with Image.open(page.image_path) as image:
                image.load()
                if image.width != page.width or image.height != page.height:
                    raise PaddleOutputValidationError(
                        f"Rendered page {page.page_number} dimensions changed."
                    )
                for order, block in enumerate(blocks, start=1):
                    bbox = _pad_box(
                        block["bbox"],
                        width=page.width,
                        height=page.height,
                        padding=self.padding_pixels,
                    )
                    region_type = str(block["region_type"])
                    region_directory = (output_root / region_type).resolve()
                    _assert_within(region_directory, output_root)
                    region_directory.mkdir(parents=True, exist_ok=True)
                    crop_path = (
                        region_directory
                        / f"page-{page.page_number:04d}-region-{order:04d}.png"
                    ).resolve()
                    _assert_within(crop_path, output_root)
                    temporary_path = crop_path.with_suffix(".tmp.png")
                    crop = image.crop(bbox)
                    try:
                        crop.save(temporary_path, format="PNG")
                        os.replace(temporary_path, crop_path)
                    finally:
                        crop.close()
                        temporary_path.unlink(missing_ok=True)

                    layout_confidence = block.get("layout_confidence")
                    ocr_confidence = block.get("ocr_confidence")
                    available = [
                        float(value)
                        for value in (layout_confidence, ocr_confidence)
                        if value is not None
                    ]
                    confidence = min(available) if available else None
                    warnings = tuple(
                        sorted(
                            set(
                                list(block.get("warnings") or [])
                                + (["low_evidence_coverage"] if page_review else [])
                            )
                        )
                    )
                    review_required = (
                        confidence is None
                        or confidence < self.review_confidence
                        or bool(warnings)
                    )
                    regions.append(
                        PaddleRegion(
                            page_number=page.page_number,
                            order=order,
                            region_type=region_type,
                            bounding_box=bbox,
                            confidence=confidence,
                            image_path=str(crop_path),
                            source_label=str(block["source_label"]),
                            ocr_text=_bounded_text(block.get("text")) or None,
                            layout_confidence=layout_confidence,
                            ocr_confidence=ocr_confidence,
                            question_id=None,
                            mapping_status="unmapped",
                            review_required=review_required,
                            warnings=warnings,
                        )
                    )
        except PaddleStructureError:
            raise
        except Exception as exc:
            raise PaddleInferenceError(
                f"Unable to crop PP-Structure output for page {page.page_number}."
            ) from exc
        return regions, page_review

    def _write_page_manifest(
        self,
        *,
        output_root: Path,
        page: PdfPage,
        normalized_result: Mapping[str, Any],
        blocks: Sequence[Mapping[str, Any]],
        ignored_blocks: Sequence[Mapping[str, Any]],
        regions: Sequence[PaddleRegion],
        page_warnings: Sequence[str],
        page_review: bool,
    ) -> Path:
        manifest_directory = (output_root / "ocr").resolve()
        _assert_within(manifest_directory, output_root)
        manifest_path = (
            manifest_directory / f"page-{page.page_number:04d}.json"
        ).resolve()
        _assert_within(manifest_path, output_root)
        payload = {
            "schema_version": "1.0",
            "processor": {
                "name": "PaddleOCR PP-StructureV3",
                "layout_model": self.layout_model_name,
                "text_recognition_model": self.text_recognition_model_name,
                "language": self.language,
                "device": self.device,
            },
            "page": {
                "page_number": page.page_number,
                "width": page.width,
                "height": page.height,
                "review_required": page_review,
                "warnings": sorted(set(page_warnings)),
            },
            "evidence": [
                {
                    **region.to_dict(),
                    # Never persist a transient absolute crop path inside OCR
                    # JSON. SQLite artifact records own path resolution.
                    "image_path": None,
                }
                for region in regions
            ],
            "ignored_blocks": [
                _manifest_block(block) for block in ignored_blocks
            ],
            "normalized_source_summary": {
                "has_layout": bool(_mapping_at(normalized_result, "layout_det_res")),
                "has_parsing": bool(normalized_result.get("parsing_res_list")),
                "has_ocr": bool(_mapping_at(normalized_result, "overall_ocr_res")),
                "normalized_block_count": len(blocks) + len(ignored_blocks),
            },
        }
        _atomic_write_json(manifest_path, payload)
        return manifest_path


def _result_json(result: Any) -> dict[str, Any]:
    value = result
    if not isinstance(value, Mapping):
        json_value = getattr(value, "json", None)
        if callable(json_value):
            try:
                value = json_value()
            except Exception as exc:
                raise PaddleOutputValidationError(
                    "PP-Structure result.json could not be read."
                ) from exc
        elif json_value is not None:
            value = json_value
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise PaddleOutputValidationError(
                "PP-Structure result.json is not valid JSON."
            ) from exc
    safe = _to_json_safe(value)
    if not isinstance(safe, dict):
        raise PaddleOutputValidationError(
            "PP-Structure result must normalize to a JSON object."
        )
    wrapped = safe.get("res")
    if isinstance(wrapped, dict):
        safe = wrapped
    return safe


def _to_json_safe(
    value: Any,
    *,
    depth: int = 0,
    counter: list[int] | None = None,
) -> Any:
    if depth > _MAX_JSON_DEPTH:
        raise PaddleOutputValidationError(
            "PP-Structure output exceeds the nesting limit."
        )
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > _MAX_JSON_ITEMS:
        raise PaddleOutputValidationError(
            "PP-Structure output exceeds the item limit."
        )
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PaddleOutputValidationError(
                "PP-Structure output contains a non-finite number."
            )
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, (str, int, float, bool)):
                raise PaddleOutputValidationError(
                    "PP-Structure output contains a non-JSON object key."
                )
            result[str(key)] = _to_json_safe(
                item,
                depth=depth + 1,
                counter=counter,
            )
        return result
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [
            _to_json_safe(item, depth=depth + 1, counter=counter)
            for item in value
        ]
    to_list = getattr(value, "tolist", None)
    if callable(to_list):
        try:
            return _to_json_safe(
                to_list(),
                depth=depth + 1,
                counter=counter,
            )
        except PaddleOutputValidationError:
            raise
        except Exception as exc:
            raise PaddleOutputValidationError(
                "PP-Structure array output could not be normalized."
            ) from exc
    raise PaddleOutputValidationError(
        "PP-Structure output contains a non-JSON value."
    )


def _layout_blocks(
    result: Mapping[str, Any],
    *,
    page: PdfPage,
) -> list[dict[str, Any]]:
    layout = _mapping_at(result, "layout_det_res")
    raw_boxes = layout.get("boxes", []) if layout else []
    if raw_boxes is None:
        return []
    if not isinstance(raw_boxes, list):
        raise PaddleOutputValidationError(
            "layout_det_res.boxes must be an array."
        )
    blocks: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_boxes):
        if not isinstance(raw, Mapping):
            raise PaddleOutputValidationError(
                f"Layout box {index} must be an object."
            )
        coordinate = (
            raw.get("coordinate")
            or raw.get("bbox")
            or raw.get("box")
        )
        blocks.append(
            {
                "label": raw.get("label") or raw.get("block_label") or "unknown",
                "bbox": _validated_box(
                    coordinate,
                    width=page.width,
                    height=page.height,
                    label=f"layout box {index}",
                ),
                "confidence": _optional_score(
                    raw.get("score", raw.get("confidence")),
                    f"layout box {index} confidence",
                ),
                "text": None,
                "warnings": [],
            }
        )
    return blocks


def _parsing_blocks(
    result: Mapping[str, Any],
    *,
    page: PdfPage,
) -> list[dict[str, Any]]:
    raw_blocks = result.get("parsing_res_list", [])
    if raw_blocks is None:
        return []
    if not isinstance(raw_blocks, list):
        raise PaddleOutputValidationError(
            "parsing_res_list must be an array."
        )
    blocks: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_blocks):
        if not isinstance(raw, Mapping):
            raise PaddleOutputValidationError(
                f"Parsing block {index} must be an object."
            )
        coordinate = (
            raw.get("block_bbox")
            or raw.get("bbox")
            or raw.get("coordinate")
        )
        blocks.append(
            {
                "label": raw.get("block_label") or raw.get("label") or "unknown",
                "bbox": _validated_box(
                    coordinate,
                    width=page.width,
                    height=page.height,
                    label=f"parsing block {index}",
                ),
                "text": _bounded_text(
                    raw.get("block_content", raw.get("content"))
                ),
                "block_id": raw.get("block_id"),
                "block_order": raw.get("block_order"),
                "warnings": [],
            }
        )
    return blocks


def _ocr_lines(
    result: Mapping[str, Any],
    *,
    page: PdfPage,
) -> list[dict[str, Any]]:
    ocr = _mapping_at(result, "overall_ocr_res")
    if not ocr:
        return []
    texts = ocr.get("rec_texts", [])
    scores = ocr.get("rec_scores", [])
    boxes = ocr.get("rec_boxes")
    if boxes is None:
        boxes = ocr.get("rec_polys", [])
    if not all(isinstance(value, list) for value in (texts, scores, boxes)):
        raise PaddleOutputValidationError(
            "OCR texts, scores, and boxes must be arrays."
        )
    if not (len(texts) == len(scores) == len(boxes)):
        raise PaddleOutputValidationError(
            "OCR texts, scores, and boxes have inconsistent lengths."
        )
    lines: list[dict[str, Any]] = []
    for index, (text, score, box) in enumerate(
        zip(texts, scores, boxes, strict=True)
    ):
        lines.append(
            {
                "text": _bounded_text(text),
                "confidence": _optional_score(
                    score,
                    f"OCR line {index} confidence",
                ),
                "bbox": _validated_box(
                    box,
                    width=page.width,
                    height=page.height,
                    label=f"OCR line {index}",
                ),
            }
        )
    return lines


def _mapping_at(value: Mapping[str, Any], key: str) -> dict[str, Any]:
    candidate = value.get(key)
    return dict(candidate) if isinstance(candidate, Mapping) else {}


def _normalise_page(page: PdfPage | Mapping[str, Any]) -> PdfPage:
    if isinstance(page, PdfPage):
        normalized = page
    else:
        try:
            normalized = PdfPage(
                page_number=int(page["page_number"]),
                image_path=str(page["image_path"]),
                width=int(page["width"]),
                height=int(page["height"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PaddleOutputValidationError(
                "Rendered-page metadata is malformed."
            ) from exc
    if (
        normalized.page_number < 1
        or normalized.width < 1
        or normalized.height < 1
    ):
        raise PaddleOutputValidationError(
            "Rendered-page metadata contains non-positive dimensions."
        )
    return normalized


def _validated_box(
    value: Any,
    *,
    width: int,
    height: int,
    label: str,
) -> tuple[int, int, int, int]:
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray)
    ):
        raise PaddleOutputValidationError(f"{label} has no valid coordinates.")
    raw: list[Any]
    if len(value) == 4 and all(
        isinstance(item, (int, float)) and not isinstance(item, bool)
        for item in value
    ):
        raw = list(value)
    else:
        points: list[tuple[float, float]] = []
        for point in value:
            if (
                not isinstance(point, Sequence)
                or isinstance(point, (str, bytes, bytearray))
                or len(point) < 2
            ):
                raise PaddleOutputValidationError(
                    f"{label} coordinates are malformed."
                )
            x_value, y_value = point[0], point[1]
            if (
                isinstance(x_value, bool)
                or isinstance(y_value, bool)
                or not isinstance(x_value, (int, float))
                or not isinstance(y_value, (int, float))
            ):
                raise PaddleOutputValidationError(
                    f"{label} coordinates must be numeric."
                )
            points.append((float(x_value), float(y_value)))
        if not points:
            raise PaddleOutputValidationError(
                f"{label} coordinates are empty."
            )
        raw = [
            min(point[0] for point in points),
            min(point[1] for point in points),
            max(point[0] for point in points),
            max(point[1] for point in points),
        ]
    numeric = [float(item) for item in raw]
    if not all(math.isfinite(item) for item in numeric):
        raise PaddleOutputValidationError(
            f"{label} contains non-finite coordinates."
        )
    x1 = max(0, min(width, math.floor(numeric[0])))
    y1 = max(0, min(height, math.floor(numeric[1])))
    x2 = max(0, min(width, math.ceil(numeric[2])))
    y2 = max(0, min(height, math.ceil(numeric[3])))
    if x2 <= x1 or y2 <= y1:
        raise PaddleOutputValidationError(
            f"{label} becomes empty after page-boundary clamping."
        )
    return x1, y1, x2, y2


def _optional_score(value: Any, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PaddleOutputValidationError(f"{label} must be numeric.")
    score = float(value)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise PaddleOutputValidationError(
            f"{label} must be a finite number from 0 to 1."
        )
    return score


def _normalise_label(value: Any) -> str:
    if value is None:
        return "unknown"
    normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return normalized or "unknown"


def _canonical_region_type(
    label: str,
    *,
    has_text: bool,
) -> tuple[str, bool]:
    if label in _GRAPH_LABELS:
        return "graph", False
    if label in _DIAGRAM_LABELS:
        return "diagram", False
    if label in _TEXT_LABELS or label in _IGNORED_CHROME_LABELS:
        return "text", False
    return ("text" if has_text else "diagram"), True


def _best_layout_match(
    parsed: Mapping[str, Any],
    layouts: Sequence[Mapping[str, Any]],
) -> tuple[int | None, Mapping[str, Any] | None]:
    parsed_label = _normalise_label(parsed.get("label"))
    candidates = [
        (
            index,
            layout,
            _intersection_over_union(parsed["bbox"], layout["bbox"]),
        )
        for index, layout in enumerate(layouts)
        if _normalise_label(layout.get("label")) == parsed_label
    ]
    if not candidates:
        return None, None
    index, layout, score = max(candidates, key=lambda item: item[2])
    if score <= 0:
        return None, None
    return index, layout


def _intersection_over_union(
    first: Sequence[int],
    second: Sequence[int],
) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection <= 0:
        return 0.0
    union = _box_area(first) + _box_area(second) - intersection
    return intersection / union if union > 0 else 0.0


def _overlap_fraction(
    child: Sequence[int],
    parent: Sequence[int],
) -> float:
    x1 = max(child[0], parent[0])
    y1 = max(child[1], parent[1])
    x2 = min(child[2], parent[2])
    y2 = min(child[3], parent[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    child_area = _box_area(child)
    return overlap / child_area if child_area > 0 else 0.0


def _box_area(box: Sequence[int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _pad_box(
    box: Sequence[int],
    *,
    width: int,
    height: int,
    padding: int,
) -> tuple[int, int, int, int]:
    return (
        max(0, box[0] - padding),
        max(0, box[1] - padding),
        min(width, box[2] + padding),
        min(height, box[3] + padding),
    )


def _minimum_confidence(
    blocks: Sequence[Mapping[str, Any]],
) -> float | None:
    scores = [
        float(block["confidence"])
        for block in blocks
        if block.get("confidence") is not None
    ]
    return min(scores) if scores else None


def _bounded_text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return value.replace("\x00", "").strip()[:_MAX_OCR_TEXT_LENGTH]


def _manifest_block(block: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "source_label": str(block.get("source_label") or "unknown"),
        "bbox": list(block["bbox"]),
        "text": _bounded_text(block.get("text")) or None,
        "layout_confidence": block.get("layout_confidence"),
        "ocr_confidence": block.get("ocr_confidence"),
        "ignored_reason": str(block.get("ignored_reason") or "not_gradable"),
        "warnings": list(block.get("warnings") or []),
    }


def _assert_within(path: Path, root: Path) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError) as exc:
        raise PaddleOutputValidationError(
            "PP-Structure output path escaped controlled storage."
        ) from exc


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


__all__ = [
    "EVIDENCE_REGION_TYPES",
    "NoEvidenceRegionsError",
    "PPStructureExtractor",
    "PaddleExtraction",
    "PaddleInferenceError",
    "PaddleModelUnavailableError",
    "PaddleOutputValidationError",
    "PaddlePageManifest",
    "PaddleRegion",
    "PaddleRuntimeUnavailableError",
    "PaddleStructureError",
]
