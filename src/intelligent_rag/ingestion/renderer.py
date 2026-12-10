"""Render page images and crop figures and tables with PyMuPDF.

Page images feed visual retrieval (ColQwen) and the evidence viewer in the
app. Crops let the app show exactly the figure or table an answer cites.

All boxes are in PDF points with a top-left origin, which is the same
convention PyMuPDF uses, so no coordinate conversion is needed here.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pymupdf

from intelligent_rag.schema import Document, Element, ElementType

logger = logging.getLogger(__name__)

# Small margin around crops so captions and axis labels are not cut off.
CROP_PADDING_POINTS = 4.0


def render_document_images(
    pdf_path: Path,
    document: Document,
    output_dir: Path,
    dpi: int = 144,
) -> Document:
    """Save page images and figure/table crops, and record their paths.

    Returns a new Document; the one passed in is left unchanged. Image paths
    are stored relative to ``output_dir`` so the processed folder can be moved
    (for example from Colab's Drive to your laptop) without breaking links.
    """
    pages_dir = output_dir / "pages"
    crops_dir = output_dir / "crops"
    pages_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    updated: list[Element] = []
    with pymupdf.open(pdf_path) as pdf:
        for element in document.elements:
            image_path = _render_element(pdf, element, pages_dir, crops_dir, dpi)
            if image_path is None:
                updated.append(element)
            else:
                relative = image_path.relative_to(output_dir).as_posix()
                updated.append(element.model_copy(update={"image_path": relative}))

    rendered = sum(1 for e in updated if e.image_path)
    logger.info("Rendered %d images for %s", rendered, document.doc_id)
    return document.model_copy(update={"elements": updated})


def _render_element(
    pdf: pymupdf.Document,
    element: Element,
    pages_dir: Path,
    crops_dir: Path,
    dpi: int,
) -> Path | None:
    """Render one element if it is a page, figure or table; otherwise return None."""
    if not element.element_type.is_visual:
        return None

    page = pdf[element.page_number - 1]  # PyMuPDF pages are 0-based

    if element.element_type is ElementType.PAGE:
        target = pages_dir / f"page_{element.page_number:04d}.png"
        page.get_pixmap(dpi=dpi).save(target)
        return target

    if element.bbox is None:
        logger.warning("No bounding box for %s, skipping crop", element.element_id)
        return None

    padded = pymupdf.Rect(
        element.bbox.x0 - CROP_PADDING_POINTS,
        element.bbox.y0 - CROP_PADDING_POINTS,
        element.bbox.x1 + CROP_PADDING_POINTS,
        element.bbox.y1 + CROP_PADDING_POINTS,
    )
    clip = padded & page.rect  # keep the crop inside the page

    if clip.is_empty:
        logger.warning("Empty crop for %s, skipping", element.element_id)
        return None

    safe_name = element.element_id.replace(":", "_")
    target = crops_dir / f"{safe_name}.png"
    page.get_pixmap(dpi=dpi, clip=clip).save(target)
    return target
