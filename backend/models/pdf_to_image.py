"""Render PDF pages to ordered PNG images using PyMuPDF."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover - compatibility with older PyMuPDF
    import fitz  # type: ignore[no-redef]


@dataclass(frozen=True, slots=True)
class PdfPage:
    page_number: int
    image_path: str
    width: int
    height: int

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


class PdfConversionError(RuntimeError):
    """Raised when an uploaded PDF cannot be rendered safely."""


class PdfToImageConverter:
    def __init__(self, dpi: int = 220, maximum_pages: int = 100) -> None:
        if dpi < 72:
            raise ValueError("dpi must be at least 72")
        self.dpi = dpi
        self.maximum_pages = maximum_pages

    def convert(self, pdf_path: Path, output_directory: Path) -> list[PdfPage]:
        output_directory.mkdir(parents=True, exist_ok=True)
        try:
            document = fitz.open(pdf_path)
        except Exception as exc:
            raise PdfConversionError("The uploaded file is not a readable PDF.") from exc

        try:
            if document.needs_pass:
                raise PdfConversionError("Password-protected PDFs are not supported.")
            if document.page_count == 0:
                raise PdfConversionError("The uploaded PDF contains no pages.")
            if document.page_count > self.maximum_pages:
                raise PdfConversionError(
                    f"The PDF has {document.page_count} pages; the limit is {self.maximum_pages}."
                )

            scale = self.dpi / 72
            matrix = fitz.Matrix(scale, scale)
            rendered_pages: list[PdfPage] = []

            for index in range(document.page_count):
                page = document.load_page(index)
                pixmap = page.get_pixmap(matrix=matrix, alpha=False, colorspace=fitz.csRGB)
                image_path = output_directory / f"page-{index + 1:04d}.png"
                pixmap.save(image_path)
                rendered_pages.append(
                    PdfPage(
                        page_number=index + 1,
                        image_path=str(image_path.resolve()),
                        width=pixmap.width,
                        height=pixmap.height,
                    )
                )
            return rendered_pages
        finally:
            document.close()
