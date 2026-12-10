"""Retriever tests. The dense retriever uses a tiny fake encoder, so no model is downloaded."""

from __future__ import annotations

import numpy as np
import pytest

from intelligent_rag.indexing.bm25 import BM25Retriever
from intelligent_rag.indexing.text_encoder import DenseRetriever
from intelligent_rag.retrieval.base import ScoredElement
from intelligent_rag.retrieval.fusion import FusionRetriever, reciprocal_rank_fusion
from intelligent_rag.schema import Element, ElementType


def _element(element_id: str, text: str) -> Element:
    return Element(
        element_id=element_id,
        doc_id="doc",
        page_number=1,
        element_type=ElementType.TEXT,
        reading_order=0,
        text=text,
    )


ELEMENTS = [
    _element("revenue", "Quarterly revenue grew by twelve percent in 2023."),
    _element("weather", "The weather in Delhi was hot and humid."),
    _element("hiring", "The company hired forty engineers last year."),
    _element("empty", ""),
]


class KeywordEncoder:
    """Fake encoder: one dimension per keyword, enough to test ranking logic."""

    KEYWORDS = ("revenue", "weather", "engineers")

    def encode(self, sentences, **kwargs):
        vectors = np.array(
            [[float(word in s.lower()) for word in self.KEYWORDS] + [0.1] for s in sentences]
        )
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_bm25_ranks_keyword_match_first():
    retriever = BM25Retriever()
    retriever.index(ELEMENTS)
    results = retriever.search("revenue growth", top_k=2)
    assert results[0].element_id == "revenue"


def test_bm25_respects_allowed_ids():
    retriever = BM25Retriever()
    retriever.index(ELEMENTS)
    results = retriever.search("revenue", top_k=5, allowed_ids={"weather", "hiring"})
    assert {r.element_id for r in results} <= {"weather", "hiring"}


def test_search_before_index_fails():
    with pytest.raises(RuntimeError):
        BM25Retriever().search("anything", top_k=1)


def test_dense_ranks_and_caches(tmp_path):
    retriever = DenseRetriever(KeywordEncoder(), model_name="fake", cache_dir=tmp_path)
    retriever.index(ELEMENTS)
    assert retriever.search("how many engineers", top_k=1)[0].element_id == "hiring"

    cached = list((tmp_path / "embeddings").glob("*.npy"))
    assert len(cached) == 1

    # A second index call must load from the cache instead of encoding again.
    class FailingEncoder:
        def encode(self, sentences, **kwargs):
            if len(sentences) > 1:
                raise AssertionError("corpus should come from the cache")
            return KeywordEncoder().encode(sentences)

    reloaded = DenseRetriever(FailingEncoder(), model_name="fake", cache_dir=tmp_path)
    reloaded.index(ELEMENTS)
    assert reloaded.search("weather today", top_k=1)[0].element_id == "weather"


def test_rrf_rewards_agreement():
    ranking_a = [ScoredElement("x", 9), ScoredElement("y", 8), ScoredElement("z", 7)]
    ranking_b = [ScoredElement("y", 0.9), ScoredElement("z", 0.8), ScoredElement("x", 0.1)]
    fused = reciprocal_rank_fusion([ranking_a, ranking_b], k=60)
    # y is ranked 2nd and 1st, beating x (1st and 3rd).
    assert [r.element_id for r in fused] == ["y", "x", "z"]


def test_fusion_retriever_combines_both():
    dense = DenseRetriever(KeywordEncoder(), model_name="fake")
    fusion = FusionRetriever([BM25Retriever(), dense], candidates_per_retriever=3)
    fusion.index(ELEMENTS)
    assert fusion.name == "bm25+dense"
    assert fusion.search("revenue in 2023", top_k=1)[0].element_id == "revenue"
