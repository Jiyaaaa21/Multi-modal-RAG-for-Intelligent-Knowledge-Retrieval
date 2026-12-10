"""Turn a PDF into a Document made of typed, located Elements.

Parsing happens in two separate steps:

1. ``convert_with_docling`` runs Docling's layout, table and OCR models. This
   needs the full ``docling`` package and is slow on a CPU, so it normally
   runs on Colab.
2. ``elements_from_docling`` maps Docling's output to our own schema. It only
   needs ``docling-core``, so it can be tested anywhere without models.

Keeping our schema separate from Docling's means we could swap the parser
later without touching retrieval, the graph or the app.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from intelligent_rag.config import IngestionConfig
from intelligent_rag.schema import BoundingBox, Document, Element, ElementType, make_doc_id

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc import DoclingDocument, NodeItem

logger = logging.getLogger(__name__)

# Docling labels we keep, and the element type each one becomes. Page headers
# and footers are left out on purpose: they repeat on every page and mostly
# add noise to retrieval.
DOCLING_LABEL_MAP: dict[str, ElementType] = {
    "title": ElementType.TITLE,
    "section_header": ElementType.SECTION_HEADER,
    "text": ElementType.TEXT,
    "paragraph": ElementType.TEXT,
    "reference": ElementType.TEXT,
    "footnote": ElementType.TEXT,
    "code": ElementType.TEXT,
    "handwritten_text": ElementType.TEXT,
    "list_item": ElementType.LIST_ITEM,
    "table": ElementType.TABLE,
    "picture": ElementType.FIGURE,
    "chart": ElementType.FIGURE,
    "caption": ElementType.CAPTION,
    "formula": ElementType.FORMULA,
}


def build_converter(config: IngestionConfig) -> DocumentConverter:
    """Create a Docling converter set up for this project.

    Docling is imported here rather than at the top of the file, so the rest
    of the module works on machines that only have ``docling-core``.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = config.ocr_enabled
    options.do_table_structure = True
    # We render page images ourselves with PyMuPDF, so Docling can skip it.
    options.generate_page_images = False
    options.generate_picture_images = False

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def convert_with_docling(
    pdf_path: Path,
    converter: DocumentConverter,
    max_pages: int | None = None,
) -> DoclingDocument:
    """Run Docling on one PDF, optionally only on its first ``max_pages`` pages."""
    if max_pages is None:
        result = converter.convert(pdf_path)
    else:
        result = converter.convert(pdf_path, page_range=(1, max_pages))
    return result.document


def parse_pdf(
    pdf_path: Path,
    config: IngestionConfig,
    converter: DocumentConverter | None = None,
) -> tuple[Document, DoclingDocument]:
    """Parse a PDF into our Document, and also return Docling's raw output.

    Pass in a ``converter`` when parsing many files; building one loads the
    models, which takes a while.
    """
    converter = converter or build_converter(config)
    doc_id = make_doc_id(pdf_path)

    logger.info("Parsing %s (doc_id=%s)", pdf_path.name, doc_id)
    docling_doc = convert_with_docling(pdf_path, converter, config.max_pages)
    document = document_from_docling(docling_doc, doc_id=doc_id, source_path=pdf_path)

    logger.info(
        "Parsed %s: %d pages, %d elements",
        pdf_path.name,
        document.num_pages,
        len(document.elements),
    )
    return document, docling_doc


def document_from_docling(
    docling_doc: DoclingDocument,
    doc_id: str,
    source_path: Path,
) -> Document:
    """Wrap the mapped elements in a Document, with title and page count."""
    elements = elements_from_docling(docling_doc, doc_id)
    title = next((e.text for e in elements if e.element_type is ElementType.TITLE), "")

    return Document(
        doc_id=doc_id,
        source_path=str(source_path),
        title=title or source_path.stem,
        num_pages=max(docling_doc.num_pages(), 1),
        elements=elements,
    )


def elements_from_docling(docling_doc: DoclingDocument, doc_id: str) -> list[Element]:
    """Map Docling items to Elements, in reading order.

    Besides the content elements, one PAGE element is added per page. Page
    elements are what page-image retrieval returns, and the graph uses them to
    connect each element to the page it sits on.
    """
    elements: list[Element] = []
    ref_to_element_id: dict[str, str] = {}
    pending_caption_refs: dict[str, list[str]] = {}
    section_stack: list[tuple[int, str]] = []  # (heading level, heading text)

    for item, _depth in docling_doc.iterate_items():
        element_type = DOCLING_LABEL_MAP.get(str(item.label.value))
        if element_type is None or not item.prov:
            continue

        provenance = item.prov[0]
        page_number = provenance.page_no
        reading_order = len(elements)

        if element_type is ElementType.SECTION_HEADER:
            level = getattr(item, "level", 1)
            section_stack = [(lvl, text) for lvl, text in section_stack if lvl < level]
            section_stack.append((level, item.text))

        element = Element(
            element_id=Element.make_id(doc_id, page_number, reading_order),
            doc_id=doc_id,
            page_number=page_number,
            element_type=element_type,
            reading_order=reading_order,
            text=_item_text(item, docling_doc),
            bbox=_top_left_bbox(item, docling_doc),
            section_path=tuple(text for _, text in section_stack),
            metadata=_item_metadata(item),
        )
        elements.append(element)
        ref_to_element_id[item.self_ref] = element.element_id

        caption_refs = [ref.cref for ref in getattr(item, "captions", [])]
        if caption_refs:
            pending_caption_refs[element.element_id] = caption_refs

    # Captions can appear before or after their figure, so link them only once
    # every element has an id.
    for element in elements:
        refs = pending_caption_refs.get(element.element_id, [])
        caption_ids = [ref_to_element_id[ref] for ref in refs if ref in ref_to_element_id]
        if caption_ids:
            element.metadata["caption_ids"] = caption_ids

    elements.extend(_page_elements(elements, docling_doc, doc_id))
    return elements


def _item_text(item: NodeItem, docling_doc: DoclingDocument) -> str:
    """Text for an item. Tables become markdown; figures use their caption for now."""
    label = str(item.label.value)
    if label == "table":
        return item.export_to_markdown(doc=docling_doc)
    if label in {"picture", "chart"}:
        # Replaced by a VLM description later when describe_figures is on.
        return item.caption_text(docling_doc)
    return getattr(item, "text", "") or ""


def _top_left_bbox(item: NodeItem, docling_doc: DoclingDocument) -> BoundingBox | None:
    """Convert Docling's box (often bottom-left origin) to our top-left convention."""
    provenance = item.prov[0]
    page = docling_doc.pages.get(provenance.page_no)
    if page is None:
        return None

    box = provenance.bbox.to_top_left_origin(page_height=page.size.height)
    return BoundingBox(x0=box.l, y0=box.t, x1=box.r, y1=box.b)


def _item_metadata(item: NodeItem) -> dict:
    metadata: dict = {"docling_ref": item.self_ref, "docling_label": str(item.label.value)}

    # Tables and paragraphs can continue onto the next page.
    extra_pages = sorted({p.page_no for p in item.prov[1:]} - {item.prov[0].page_no})
    if extra_pages:
        metadata["continues_on_pages"] = extra_pages

    if str(item.label.value) == "section_header":
        metadata["heading_level"] = getattr(item, "level", 1)
    return metadata


def _page_elements(
    content: list[Element],
    docling_doc: DoclingDocument,
    doc_id: str,
) -> list[Element]:
    """Create one PAGE element per page, holding all of that page's text."""
    pages: list[Element] = []
    next_order = len(content)

    for page_number in sorted(docling_doc.pages):
        page = docling_doc.pages[page_number]
        page_text = "\n".join(e.text for e in content if e.page_number == page_number and e.text)
        pages.append(
            Element(
                element_id=Element.make_id(doc_id, page_number, next_order),
                doc_id=doc_id,
                page_number=page_number,
                element_type=ElementType.PAGE,
                reading_order=next_order,
                text=page_text,
                bbox=BoundingBox(x0=0, y0=0, x1=page.size.width, y1=page.size.height),
            )
        )
        next_order += 1
    return pages
