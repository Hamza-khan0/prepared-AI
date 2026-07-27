from pathlib import Path

import pymupdf

from backend.models.pdf_to_image import PdfToImageConverter


def create_pdf(path: Path, page_count: int = 2) -> None:
    document = pymupdf.open()
    for number in range(1, page_count + 1):
        page = document.new_page(width=300, height=200)
        page.insert_text((30, 60), f"Question {number}: answer [{number}]")
    document.save(path)
    document.close()


def test_converter_renders_ordered_png_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scheme.pdf"
    create_pdf(pdf_path)

    pages = PdfToImageConverter(dpi=144, maximum_pages=5).convert(pdf_path, tmp_path / "pages")

    assert [page.page_number for page in pages] == [1, 2]
    assert all(Path(page.image_path).is_file() for page in pages)
    assert all(page.width == 600 and page.height == 400 for page in pages)
