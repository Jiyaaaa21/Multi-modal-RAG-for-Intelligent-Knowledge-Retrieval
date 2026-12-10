"""Tests for the ingestion step.

These do not run Docling's models. Instead they build a small DoclingDocument
by hand, which checks our mapping logic quickly on any machine. Docling
itself is exercised by the Colab notebook on real PDFs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

docling_types = pytest.importorskip("docling_core.types.doc")
pymupdf = pytest.importorskip("pymupdf")

from intelligent_rag.ingestion.parser import document_from_docling  # noqa: E402
from intelligent_rag.ingestion.renderer import render_document_images  # noqa: E402
from intelligent_rag.schema import ElementType  # noqa: E402

PAGE_WIDTH = 600.0
PAGE_HEIGHT = 800.0


def _box(left: float, top: float, right: float, bottom: float):
    """A Docling box in its default bottom-left coordinates."""
    return docling_types.BoundingBox(
        l=left, t=top, r=right, b=bottom, coord_origin=docling_types.CoordOrigin.BOTTOMLEFT
    )


def _prov(page: int, box):
    return docling_types.ProvenanceItem(page_no=page, bbox=box, charspan=(0, 0))


@pytest.fixture
def docling_doc():
    """Two pages: a section with text, a captioned figure and a table, then a footer."""
    doc = docling_types.DoclingDocument(name="sample")
    doc.add_page(page_no=1, size=docling_types.Size(width=PAGE_WIDTH, height=PAGE_HEIGHT))
    doc.add_page(page_no=2, size=docling_types.Size(width=PAGE_WIDTH, height=PAGE_HEIGHT))

    doc.add_heading("1 Introduction", level=1, prov=_prov(1, _box(50, 780, 300, 760)))
    doc.add_text(
        label=docling_types.DocItemLabel.TEXT,
        text="As shown in Figure 1, retrieval improves.",
        prov=_prov(1, _box(50, 750, 550, 700)),
    )
    caption = doc.add_text(
        label=docling_types.DocItemLabel.CAPTION,
        text="Figure 1: Recall by method.",
        prov=_prov(1, _box(50, 400, 550, 380)),
    )
    doc.add_picture(caption=caption, prov=_prov(1, _box(50, 690, 550, 410)))

    doc.add_heading("1.1 Results", level=2, prov=_prov(2, _box(50, 780, 300, 760)))
    cells = [
        docling_types.TableCell(
            text=value,
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=column,
            end_col_offset_idx=column + 1,
        )
        for column, value in enumerate(["Method", "Recall"])
    ]
    table_data = docling_types.TableData(num_rows=1, num_cols=2, table_cells=cells)
    doc.add_table(data=table_data, prov=_prov(2, _box(50, 700, 550, 600)))
    doc.add_text(
        label=docling_types.DocItemLabel.PAGE_FOOTER,
        text="Page 2",
        prov=_prov(2, _box(280, 30, 320, 20)),
    )
    return doc


@pytest.fixture
def document(docling_doc):
    return document_from_docling(docling_doc, doc_id="testdoc", source_path=Path("sample.pdf"))


def test_footer_is_dropped(document):
    assert all("Page 2" != e.text for e in document.elements)


def test_element_types_in_reading_order(document):
    content_types = [
        e.element_type for e in document.elements if e.element_type is not ElementType.PAGE
    ]
    assert content_types == [
        ElementType.SECTION_HEADER,
        ElementType.TEXT,
        ElementType.CAPTION,
        ElementType.FIGURE,
        ElementType.SECTION_HEADER,
        ElementType.TABLE,
    ]


def test_one_page_element_per_page(document):
    pages = [e for e in document.elements if e.element_type is ElementType.PAGE]
    assert [p.page_number for p in pages] == [1, 2]
    assert "retrieval improves" in pages[0].text


def test_ids_are_unique(document):
    ids = [e.element_id for e in document.elements]
    assert len(ids) == len(set(ids))


def test_box_converted_to_top_left_origin(document):
    figure = next(e for e in document.elements if e.element_type is ElementType.FIGURE)
    assert figure.bbox.y0 == pytest.approx(PAGE_HEIGHT - 690)
    assert figure.bbox.y1 == pytest.approx(PAGE_HEIGHT - 410)


def test_figure_linked_to_its_caption(document):
    figure = next(e for e in document.elements if e.element_type is ElementType.FIGURE)
    caption = next(e for e in document.elements if e.element_type is ElementType.CAPTION)
    assert figure.metadata["caption_ids"] == [caption.element_id]
    assert figure.text == "Figure 1: Recall by method."


def test_section_paths_follow_heading_levels(document):
    table = next(e for e in document.elements if e.element_type is ElementType.TABLE)
    text = next(e for e in document.elements if e.element_type is ElementType.TEXT)
    assert text.section_path == ("1 Introduction",)
    assert table.section_path == ("1 Introduction", "1.1 Results")


def test_table_exported_as_markdown(document):
    table = next(e for e in document.elements if e.element_type is ElementType.TABLE)
    assert "| Method" in table.text and "Recall" in table.text


def test_renderer_writes_pages_and_crops(document, tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    with pymupdf.open() as pdf:
        for _ in range(document.num_pages):
            pdf.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        pdf.save(pdf_path)

    rendered = render_document_images(pdf_path, document, tmp_path / "out", dpi=72)

    with_images = [e for e in rendered.elements if e.image_path]
    rendered_types = sorted(e.element_type.value for e in with_images)
    assert rendered_types == ["figure", "page", "page", "table"]
    for element in with_images:
        assert (tmp_path / "out" / element.image_path).exists()
