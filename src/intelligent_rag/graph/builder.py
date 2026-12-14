"""Build the evidence-link graph from document structure alone.

No model is called here: every link comes from where elements sit in the
document (page, reading order) or from what the parser recorded (captions).
That keeps graph building nearly free, which is the point of RQ3.

Supported link types:

    same_page       elements on the same page; weaker when far apart in reading order
    adjacent_page   elements on consecutive pages of the same document
    caption_of      a figure or table and its caption (Docling-parsed documents only;
                    MMDocRAG quotes carry no caption links)
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from intelligent_rag.schema import EdgeType, Element, ElementType

logger = logging.getLogger(__name__)

SUPPORTED_EDGE_TYPES = (EdgeType.SAME_PAGE, EdgeType.ADJACENT_PAGE, EdgeType.CAPTION_OF)


@dataclass(frozen=True)
class Neighbor:
    element_id: str
    edge_type: EdgeType
    weight: float


class EvidenceGraph:
    """Undirected, weighted links between elements, stored as adjacency lists."""

    def __init__(self, adjacency: Mapping[str, list[Neighbor]]) -> None:
        self._adjacency = dict(adjacency)

    def neighbors(self, element_id: str) -> list[Neighbor]:
        return self._adjacency.get(element_id, [])

    @property
    def num_edges(self) -> int:
        return sum(len(links) for links in self._adjacency.values()) // 2

    def edge_type_counts(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for links in self._adjacency.values():
            for link in links:
                counts[link.edge_type.value] += 1
        return {name: count // 2 for name, count in counts.items()}

    def to_networkx(self):
        """A NetworkX copy, for drawing the graph in the app later."""
        import networkx as nx

        graph = nx.Graph()
        for source, links in self._adjacency.items():
            for link in links:
                graph.add_edge(
                    source, link.element_id, type=link.edge_type.value, weight=link.weight
                )
        return graph


def build_graph(
    elements: Sequence[Element],
    edge_types: Sequence[EdgeType],
    edge_weights: Mapping[EdgeType, float],
    near_window: int = 2,
    far_factor: float = 0.5,
) -> EvidenceGraph:
    unsupported = [t for t in edge_types if t not in SUPPORTED_EDGE_TYPES]
    if unsupported:
        supported = ", ".join(t.value for t in SUPPORTED_EDGE_TYPES)
        raise ValueError(f"Unsupported edge types {unsupported}. Supported: {supported}")

    # Whole-page nodes would link to everything on their page; leave them out.
    content = [e for e in elements if e.element_type is not ElementType.PAGE]
    pages: dict[tuple[str, int], list[Element]] = defaultdict(list)
    for element in content:
        pages[(element.doc_id, element.page_number)].append(element)

    adjacency: dict[str, list[Neighbor]] = defaultdict(list)

    def link(a: Element, b: Element, edge_type: EdgeType, weight: float) -> None:
        if weight <= 0:
            return
        adjacency[a.element_id].append(Neighbor(b.element_id, edge_type, weight))
        adjacency[b.element_id].append(Neighbor(a.element_id, edge_type, weight))

    if EdgeType.SAME_PAGE in edge_types:
        alpha = edge_weights.get(EdgeType.SAME_PAGE, 1.0)
        for group in pages.values():
            for i, first in enumerate(group):
                for second in group[i + 1 :]:
                    distance = abs(first.reading_order - second.reading_order)
                    proximity = 1.0 if distance <= near_window else far_factor
                    link(first, second, EdgeType.SAME_PAGE, alpha * proximity)

    if EdgeType.ADJACENT_PAGE in edge_types:
        alpha = edge_weights.get(EdgeType.ADJACENT_PAGE, 1.0)
        for (doc_id, page_number), group in pages.items():
            # Only look forward, so each pair of pages is linked once.
            for first in group:
                for second in pages.get((doc_id, page_number + 1), []):
                    link(first, second, EdgeType.ADJACENT_PAGE, alpha)

    if EdgeType.CAPTION_OF in edge_types:
        alpha = edge_weights.get(EdgeType.CAPTION_OF, 1.0)
        by_id = {e.element_id: e for e in content}
        for element in content:
            for caption_id in element.metadata.get("caption_ids", []):
                if caption_id in by_id:
                    link(by_id[caption_id], element, EdgeType.CAPTION_OF, alpha)

    graph = EvidenceGraph(adjacency)
    logger.info("Built evidence graph: %d edges %s", graph.num_edges, graph.edge_type_counts())
    return graph
