from pathlib import Path

import pymupdf

from backend.models.marking_scheme_parser import MarkingSchemeParser
from backend.models.native_pdf_extractor import NativePdfExtractor
from backend.models.pdf_to_image import PdfToImageConverter


def draw_table(page: pymupdf.Page) -> None:
    x_positions = [50, 150, 385, 500, 550]
    y_positions = [100, 130, 210]
    for x in x_positions:
        page.draw_line((x, y_positions[0]), (x, y_positions[-1]))
    for y in y_positions:
        page.draw_line((x_positions[0], y), (x_positions[-1], y))
    page.insert_text((58, 120), "Question number", fontsize=8)
    page.insert_text((225, 120), "Answer", fontsize=9)
    page.insert_text((425, 120), "Notes", fontsize=9)
    page.insert_text((512, 120), "Marks", fontsize=9)
    page.insert_text((60, 160), "1 (a)", fontsize=10)
    page.insert_text((160, 160), "Expected response", fontsize=10)
    page.insert_text((395, 160), "Allow equivalent", fontsize=9)
    page.insert_text((520, 160), "5", fontsize=10)
    page.insert_text((350, 240), "Total for Question 1 = 5 marks", fontsize=10)


def create_native_scheme(path: Path) -> None:
    document = pymupdf.open()
    cover = document.new_page(width=595, height=842)
    cover.insert_text((60, 80), "Mark Scheme (Results)", fontsize=16)
    cover.insert_text((60, 110), "Summer 2023", fontsize=12)
    cover.insert_text((60, 140), "Pearson Edexcel International GCSE", fontsize=12)
    cover.insert_text((60, 170), "In Physics (4PH1) Paper 2PR", fontsize=12)
    cover.insert_text((60, 200), "Question Paper Log Number P71958RA", fontsize=10)
    cover.insert_text((60, 225), "Publications Code 4PH1_2PR_2306_MS", fontsize=10)
    marking_page = document.new_page(width=595, height=842)
    draw_table(marking_page)
    document.save(path)
    document.close()


def test_native_extraction_recovers_identity_table_and_totals(tmp_path: Path) -> None:
    pdf_path = tmp_path / "native-scheme.pdf"
    create_native_scheme(pdf_path)
    rendered = PdfToImageConverter(dpi=144, maximum_pages=5).convert(pdf_path, tmp_path / "pages")

    extraction = NativePdfExtractor().extract(pdf_path, rendered)
    result = MarkingSchemeParser().parse("UPLOAD-1", extraction)

    assert extraction["quality"]["usable"] is True
    assert result["paper_number"] == "4PH1/2PR"
    assert result["document_metadata"]["subject"] == "Physics"
    assert result["total_questions"] == 1
    assert result["maximum_marks"] == 5
    assert result["questions"][0]["criteria"][0]["description"] == "Expected response"
    assert result["validation"]["is_valid"] is True
