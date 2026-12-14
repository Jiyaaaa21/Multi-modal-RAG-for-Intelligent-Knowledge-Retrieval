"""Tests for the evidence-link graph, graph expansion, visual slots and pipeline checks."""

from __future__ import annotations

from functools import partial

import pytest

from intelligent_rag.config import load_config, parse_overrides
from intelligent_rag.graph.builder import build_graph
from intelligent_rag.graph.expansion import GraphExpansionRetriever
from intelligent_rag.retrieval.base import Retriever, ScoredElement
from intelligent_rag.retrieval.pipeline import build_retriever
from intelligent_rag.retrieval.slots import SlotFusionRetriever
from intelligent_rag.schema import EdgeType, Element, ElementType

WEIGHTS = {EdgeType.SAME_PAGE: 1.0, EdgeType.ADJACENT_PAGE: 0.5, EdgeType.CAPTION_OF: 1.0}
ALL_TYPES = [EdgeType.SAME_PAGE, EdgeType.ADJACENT_PAGE, EdgeType.CAPTION_OF]


def _element(element_id, page, order, element_type=ElementType.TEXT, doc="doc", **metadata):
    return Element(
        element_id=element_id,
        doc_id=doc,
        page_number=page,
        element_type=element_type,
        reading_order=order,
        metadata=metadata,
    )


ELEMENTS = [
    _element("p1_text", page=1, order=1),
    _element("p1_figure", page=1, order=2, element_type=ElementType.FIGURE),
    _element("p1_far", page=1, order=9),
    _element("p2_text", page=2, order=10),
    _element("p5_text", page=5, order=40),
    _element("other_doc", page=1, order=1, doc="other"),
    _element("page_node", page=1, order=99, element_type=ElementType.PAGE),
]


class FixedRetriever(Retriever):
    """Returns a fixed ranking, so expansion can be tested on its own."""

    def __init__(self, ranking: list[str], name: str = "fixed") -> None:
        self.ranking = ranking
        self.name = name

    def index(self, elements):
        pass

    def search(self, query, top_k, allowed_ids=None):
        ids = [i for i in self.ranking if allowed_ids is None or i in allowed_ids]
        return [ScoredElement(i, 1.0 / rank) for rank, i in enumerate(ids[:top_k], start=1)]


def _weights(graph, source):
    return {n.element_id: (n.edge_type, n.weight) for n in graph.neighbors(source)}


def test_same_page_links_weaken_with_distance():
    graph = build_graph(ELEMENTS, ALL_TYPES, WEIGHTS, near_window=2, far_factor=0.5)
    links = _weights(graph, "p1_text")
    assert links["p1_figure"] == (EdgeType.SAME_PAGE, 1.0)
    assert links["p1_far"] == (EdgeType.SAME_PAGE, 0.5)


def test_adjacent_pages_link_but_distant_pages_and_documents_do_not():
    graph = build_graph(ELEMENTS, ALL_TYPES, WEIGHTS)
    links = _weights(graph, "p1_text")
    assert links["p2_text"] == (EdgeType.ADJACENT_PAGE, 0.5)
    assert "p5_text" not in links
    assert "other_doc" not in links
    assert graph.neighbors("page_node") == []


def test_caption_links_come_from_parser_metadata():
    elements = [
        _element("caption", page=1, order=1, element_type=ElementType.CAPTION),
        _element(
            "figure", page=3, order=2, element_type=ElementType.FIGURE, caption_ids=["caption"]
        ),
    ]
    graph = build_graph(elements, [EdgeType.CAPTION_OF], WEIGHTS)
    assert _weights(graph, "figure") == {"caption": (EdgeType.CAPTION_OF, 1.0)}


def test_unsupported_edge_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        build_graph(ELEMENTS, [EdgeType.SEMANTIC], WEIGHTS)


def _expander(ranking, **settings):
    factory = partial(build_graph, edge_types=ALL_TYPES, edge_weights=WEIGHTS)
    retriever = GraphExpansionRetriever(FixedRetriever(ranking), factory, **settings)
    retriever.index(ELEMENTS)
    return retriever


def test_expansion_adds_neighbours_of_top_seed_best_first():
    retriever = _expander(["p1_text"], num_seeds=1, min_score=0.1, max_expansion=10)
    results = retriever.search("q", top_k=1)
    assert [r.element_id for r in results] == ["p1_text", "p1_figure", "p1_far", "p2_text"]
    assert {r.source for r in results[1:]} == {"graph"}


def test_confidence_gate_drops_links_from_low_ranked_seeds():
    # p2_text is seed rank 2, so its link to p1_far scores 0.5 / 2 = 0.25 < 0.3.
    retriever = _expander(["p5_text", "p2_text"], num_seeds=2, min_score=0.3, max_expansion=10)
    added = [r.element_id for r in retriever.search("q", top_k=2)[2:]]
    assert added == []


def test_expansion_respects_allowed_ids_and_cap():
    retriever = _expander(["p1_text"], num_seeds=1, min_score=0.0, max_expansion=1)
    results = retriever.search("q", top_k=1, allowed_ids={"p1_text", "p2_text"})
    assert [r.element_id for r in results] == ["p1_text", "p2_text"]


def test_slot_fusion_adds_new_secondary_results_with_their_own_ranks():
    slots = SlotFusionRetriever(
        FixedRetriever(["p1_text", "p1_figure"]),
        FixedRetriever(["p1_figure", "p2_text", "p5_text"], name="visual"),
        num_slots=1,
    )
    results = slots.search("q", top_k=2)
    assert [r.element_id for r in results] == ["p1_text", "p1_figure", "p2_text"]
    assert (results[2].source, results[2].source_rank) == ("visual", 2)


def test_visual_slot_seeds_use_their_own_rank():
    # The image slot is 3rd overall but 1st among images, so it still seeds expansion.
    slots = SlotFusionRetriever(
        FixedRetriever(["other_doc", "p5_text"]),
        FixedRetriever(["p2_text"], name="visual"),
        num_slots=1,
    )
    factory = partial(build_graph, edge_types=ALL_TYPES, edge_weights=WEIGHTS)
    retriever = GraphExpansionRetriever(slots, factory, num_seeds=1, min_score=0.1)
    retriever.index(ELEMENTS)
    added = {r.element_id for r in retriever.search("q", top_k=2) if r.source == "graph"}
    assert added == {"p1_text", "p1_figure", "p1_far"}


def test_pipeline_requires_reranker_for_candidate_adders():
    config = load_config(overrides={"graph": {"enabled": True}})
    with pytest.raises(ValueError, match="use_reranker"):
        build_retriever(config)


def test_parse_overrides_builds_nested_typed_values():
    overrides = parse_overrides(
        ["graph.num_seeds=3", "graph.edge_types=[same_page]", "retrieval.use_reranker=true"]
    )
    assert overrides == {
        "graph": {"num_seeds": 3, "edge_types": ["same_page"]},
        "retrieval": {"use_reranker": True},
    }
    with pytest.raises(ValueError):
        parse_overrides(["no_equals_sign"])
