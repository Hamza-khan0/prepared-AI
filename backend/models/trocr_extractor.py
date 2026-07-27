"""Printed-text extraction with line segmentation and lazy TrOCR loading."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image

from .pdf_to_image import PdfPage


@dataclass(frozen=True, slots=True)
class OCRLine:
    line_number: int
    text: str
    bounding_box: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class OCRPage:
    page_number: int
    image_path: str
    text: str
    lines: list[OCRLine]

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "image_path": self.image_path,
            "text": self.text,
            "lines": [asdict(line) for line in self.lines],
        }


class TrOCRExtractionError(RuntimeError):
    """Raised when the OCR model cannot process the rendered pages."""


class TrOCRExtractor:
    """Segments printed pages into text lines before passing them to TrOCR.

    TrOCR is designed for text-line images rather than complete document pages.
    The lightweight OpenCV segmentation here preserves each line's source box
    while keeping model loading lazy so application startup remains fast.
    """

    def __init__(self, model_name: str, batch_size: int = 8) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._processor: Any | None = None
        self._model: Any | None = None
        self._device = "cpu"
        self._load_lock = Lock()

    def _load_model(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                self._processor = TrOCRProcessor.from_pretrained(self.model_name)
                self._model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
                self._model.to(self._device)
                self._model.eval()
            except Exception as exc:
                raise TrOCRExtractionError(
                    f"Unable to load TrOCR model '{self.model_name}'. "
                    "Check the model name and network/model cache availability."
                ) from exc

    @staticmethod
    def _segment_lines(image: Image.Image) -> list[tuple[tuple[int, int, int, int], Image.Image]]:
        rgb = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

        width = binary.shape[1]
        kernel_width = max(20, width // 35)
        connected = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 3)))
        contours = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]

        boxes: list[tuple[int, int, int, int]] = []
        minimum_width = max(25, width // 100)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w >= minimum_width and h >= 8:
                boxes.append((x, y, x + w, y + h))

        # Merge boxes that occupy the same visual line.
        boxes.sort(key=lambda box: (box[1], box[0]))
        merged: list[list[int]] = []
        for x1, y1, x2, y2 in boxes:
            if merged and y1 <= merged[-1][3] and abs(y1 - merged[-1][1]) < max(12, y2 - y1):
                current = merged[-1]
                current[0] = min(current[0], x1)
                current[1] = min(current[1], y1)
                current[2] = max(current[2], x2)
                current[3] = max(current[3], y2)
            else:
                merged.append([x1, y1, x2, y2])

        segments: list[tuple[tuple[int, int, int, int], Image.Image]] = []
        for x1, y1, x2, y2 in merged:
            pad_x, pad_y = 12, 7
            box = (
                max(0, x1 - pad_x),
                max(0, y1 - pad_y),
                min(image.width, x2 + pad_x),
                min(image.height, y2 + pad_y),
            )
            segments.append((box, image.crop(box).convert("RGB")))
        return segments

    @staticmethod
    def _chunks(items: list[Image.Image], size: int) -> Iterable[list[Image.Image]]:
        for index in range(0, len(items), size):
            yield items[index : index + size]

    def _recognize(self, images: list[Image.Image]) -> list[str]:
        self._load_model()
        if not images:
            return []
        try:
            import torch

            texts: list[str] = []
            for chunk in self._chunks(images, self.batch_size):
                pixel_values = self._processor(images=chunk, return_tensors="pt").pixel_values
                pixel_values = pixel_values.to(self._device)
                with torch.inference_mode():
                    generated_ids = self._model.generate(pixel_values, max_new_tokens=128)
                texts.extend(self._processor.batch_decode(generated_ids, skip_special_tokens=True))
            return [text.strip() for text in texts]
        except Exception as exc:
            raise TrOCRExtractionError("TrOCR failed while reading the marking scheme.") from exc

    def extract(self, pages: list[PdfPage]) -> dict[str, Any]:
        ocr_pages: list[OCRPage] = []
        for page in pages:
            try:
                with Image.open(Path(page.image_path)) as source_image:
                    segments = self._segment_lines(source_image)
            except Exception as exc:
                raise TrOCRExtractionError(f"Unable to read rendered page {page.page_number}.") from exc

            boxes = [box for box, _ in segments]
            texts = self._recognize([image for _, image in segments])
            lines = [
                OCRLine(line_number=index + 1, text=text, bounding_box=box)
                for index, (box, text) in enumerate(zip(boxes, texts, strict=True))
                if text
            ]
            ocr_pages.append(
                OCRPage(
                    page_number=page.page_number,
                    image_path=page.image_path,
                    text="\n".join(line.text for line in lines),
                    lines=lines,
                )
            )

        return {
            "engine": "trocr",
            "model": self.model_name,
            "pages": [page.to_dict() for page in ocr_pages],
        }
