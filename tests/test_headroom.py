"""Headroom analysis on a tiny hand-built document."""

from __future__ import annotations

import pytest

from intelligent_rag.evaluation.datasets.base import Benchmark, EvalQuery
from intelligent_rag.evaluation.headroom import HeadroomSettings, analyze_headroom, classify
from intelligent_rag.schema import Element, ElementType


def _element(element_id, page, order, element_type=ElementType.TEXT):
    return Element(
        element_id=element_id,
        doc_id="doc",
        page_number=page,
        element_type=element_type,
        reading_order=order,
    )


ELEMENTS = {
    e.element_id: e
    for e in [
        _element("seed", page=3, order=10),
        _element("near", page=3, order=11, element_type=ElementType.FIGURE),
        _element("far", page=3, order=20),
        _element("next_page", page=4, order=25),
        _element("distant", page=9, order=60),
    ]
}


def test_classify_by_page_and_reading_order():
    seeds = [ELEMENTS["seed"]]
    assert classify(ELEMENTS["near"], seeds, window=2) == "same_page_near"
    assert classify(ELEMENTS["far"], seeds, window=2) == "same_page_far"
    assert classify(ELEMENTS["next_page"], seeds, window=2) == "adjacent_page"
    assert classify(ELEMENTS["distant"], seeds, window=2) == "elsewhere"


def test_analysis_counts_missing_items_and_oracle_recovery():
    queries = [
        EvalQuery("q1", "?", "doc", frozenset({"seed", "near"})),  # near item missing
        EvalQuery("q2", "?", "doc", frozenset({"seed", "distant"})),  # distant item missing
        EvalQuery("q3", "?", "doc", frozenset({"seed"})),  # complete
    ]
    benchmark = Benchmark("toy", queries, ELEMENTS)
    rows = [{"query_id": q.query_id, "ranked_ids": ["seed"]} for q in queries]

    report = analyze_headroom(rows, benchmark, HeadroomSettings(top_k=1, num_seeds=1))

    assert report["incomplete_queries"] == 2
    assert report["missing_items"]["all"]["count"] == 2
    assert report["missing_items"]["visual"]["same_page_near"] == 1.0
    assert report["missing_items"]["text"]["elsewhere"] == 1.0
    assert report["oracle_recovery"]["same_page_only"] == pytest.approx(0.5)
    # Every unretrieved element appears once per category in the chance baseline.
    assert report["chance_share"]["elsewhere"] == pytest.approx(0.25)
