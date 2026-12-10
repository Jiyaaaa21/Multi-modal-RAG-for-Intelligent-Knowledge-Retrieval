"""Metric tests with small, hand-checked examples."""

from __future__ import annotations

import math

import pytest

from intelligent_rag.evaluation.evidence_metrics import (
    full_evidence_recall_at_k,
    modality_recall_at_k,
)
from intelligent_rag.evaluation.retrieval_metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from intelligent_rag.evaluation.stats import paired_bootstrap
from intelligent_rag.schema import Element, ElementType

RANKED = ["a", "x", "b", "y", "c"]
GOLD = {"a", "b", "c"}


def test_recall_and_precision():
    assert recall_at_k(RANKED, GOLD, 3) == pytest.approx(2 / 3)
    assert precision_at_k(RANKED, GOLD, 3) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, GOLD, 5) == 1.0


def test_hit_and_reciprocal_rank():
    assert hit_at_k(RANKED, GOLD, 1) == 1.0
    assert reciprocal_rank(["x", "y", "a"], GOLD) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], GOLD) == 0.0


def test_ndcg_matches_hand_calculation():
    # Gold at ranks 1 and 3 out of 2 gold items.
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "x", "b"], {"a", "b"}, 10) == pytest.approx(expected)


def test_full_evidence_needs_every_gold_item():
    assert full_evidence_recall_at_k(RANKED, GOLD, 3) == 0.0
    assert full_evidence_recall_at_k(RANKED, GOLD, 5) == 1.0


def test_empty_gold_scores_zero():
    assert recall_at_k(RANKED, set(), 5) == 0.0
    assert full_evidence_recall_at_k(RANKED, set(), 5) == 0.0


def test_modality_recall_splits_text_and_visual():
    def element(element_id: str, element_type: ElementType) -> Element:
        return Element(
            element_id=element_id,
            doc_id="d",
            page_number=1,
            element_type=element_type,
            reading_order=0,
        )

    elements = {
        "t1": element("t1", ElementType.TEXT),
        "f1": element("f1", ElementType.FIGURE),
        "tab": element("tab", ElementType.TABLE),
    }
    result = modality_recall_at_k(["t1", "f1"], {"t1", "f1", "tab"}, 2, elements)
    assert result == {"text": 1.0, "visual": 0.5}

    text_only = modality_recall_at_k(["t1"], {"t1"}, 1, elements)
    assert text_only["visual"] is None


def test_bootstrap_detects_clear_improvement():
    worse = [0.0] * 50 + [1.0] * 50
    better = [1.0] * 90 + [0.0] * 10
    result = paired_bootstrap(worse, better, num_samples=2000)
    assert result.difference == pytest.approx(0.4)
    assert result.significant
    assert result.ci_low > 0


def test_bootstrap_finds_no_difference_between_identical_runs():
    scores = [0.0, 1.0] * 50
    result = paired_bootstrap(scores, scores, num_samples=2000)
    assert result.difference == 0.0
    assert not result.significant
