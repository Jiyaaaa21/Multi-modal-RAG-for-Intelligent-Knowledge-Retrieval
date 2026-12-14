"""Core data types shared by every stage of the pipeline.

A Document is parsed into Elements (paragraphs, tables, figures, captions and
so on). Edges connect Elements and together form the evidence-link graph.

Every Element keeps its page number and bounding box, so any answer can be
traced back to the exact place in the source document it came from.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ElementType(str, Enum):
    """Kinds of content a parsed document can contain."""

    TITLE = "title"
    SECTION_HEADER = "section_header"
    TEXT = "text"
    LIST_ITEM = "list_item"
    TABLE = "table"
    FIGURE = "figure"
    CAPTION = "caption"
    FORMULA = "formula"
    PAGE = "page"  # whole-page node, used for page-image retrieval

    @property
    def is_visual(self) -> bool:
        return self in {ElementType.TABLE, ElementType.FIGURE, ElementType.PAGE}


class EdgeType(str, Enum):
    """Kinds of links between elements in the evidence-link graph."""

    CAPTION_OF = "caption_of"  # caption -> the figure or table it describes
    REFERS_TO = "refers_to"  # text saying "see Table 3" -> that table
    SAME_SECTION = "same_section"  # elements under the same heading
    NEXT_IN_ORDER = "next_in_order"  # neighbours in reading order
    ON_PAGE = "on_page"  # element -> its page node
    SAME_PAGE = "same_page"  # two elements printed on the same page
    ADJACENT_PAGE = "adjacent_page"  # elements on consecutive pages
    SEMANTIC = "semantic"  # embedding similarity, the one non-parser link

    @property
    def is_parser_derived(self) -> bool:
        """True for links that come from document structure, not from a model."""
        return self is not EdgeType.SEMANTIC


class BoundingBox(BaseModel):
    """A rectangle on a page, in PDF points, with the origin at the top left."""

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _check_corners(self) -> BoundingBox:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"Invalid box: ({self.x0}, {self.y0}) to ({self.x1}, {self.y1})")
        return self

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    def normalized(self, page_width: float, page_height: float) -> BoundingBox:
        """Scale the box to the 0-1 range so it can be drawn on any page image."""
        return BoundingBox(
            x0=self.x0 / page_width,
            y0=self.y0 / page_height,
            x1=self.x1 / page_width,
            y1=self.y1 / page_height,
        )


class Element(BaseModel):
    """One piece of evidence: a paragraph, table, figure, caption or page."""

    element_id: str
    doc_id: str
    page_number: int = Field(ge=1)  # 1-based, matching what users see in a PDF viewer
    element_type: ElementType
    reading_order: int = Field(ge=0)
    text: str = ""  # extracted text, table markdown, or figure description
    bbox: BoundingBox | None = None
    section_path: tuple[str, ...] = ()  # e.g. ("3 Method", "3.2 Retrieval")
    image_path: str | None = None  # cropped image for figures, tables and pages
    metadata: dict[str, Any] = Field(default_factory=dict)

    @staticmethod
    def make_id(doc_id: str, page_number: int, reading_order: int) -> str:
        """Build a stable, readable id such as 'a1b2c3d4e5f6:p3:e17'."""
        return f"{doc_id}:p{page_number}:e{reading_order}"

    @property
    def citation(self) -> str:
        return f"{self.doc_id}, p. {self.page_number}"


class Edge(BaseModel):
    """A directed, typed link between two elements."""

    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _no_self_loops(self) -> Edge:
        if self.source_id == self.target_id:
            raise ValueError(f"Edge cannot point to itself: {self.source_id}")
        return self


class Document(BaseModel):
    """A parsed source file and all the elements extracted from it."""

    doc_id: str
    source_path: str
    title: str = ""
    num_pages: int = Field(ge=1)
    elements: list[Element] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_elements(self) -> Document:
        for element in self.elements:
            if element.doc_id != self.doc_id:
                raise ValueError(f"{element.element_id} belongs to another document")
            if element.page_number > self.num_pages:
                raise ValueError(f"{element.element_id} is on a page past the end of the document")
        return self

    def get(self, element_id: str) -> Element | None:
        return next((e for e in self.elements if e.element_id == element_id), None)

    def elements_on_page(self, page_number: int) -> list[Element]:
        return [e for e in self.elements if e.page_number == page_number]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Document:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def make_doc_id(file_path: Path) -> str:
    """Derive a document id from the file's contents.

    The same file always gets the same id, whatever it is named, which keeps
    cached results and experiment runs reproducible.
    """
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:12]
