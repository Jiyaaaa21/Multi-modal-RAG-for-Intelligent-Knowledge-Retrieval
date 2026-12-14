"""Tests for the reranker, the visual retriever and indexing-cost reporting.

Fake models stand in for the cross-encoder and ColQwen, so these run
anywhere in a second, without downloading weights or needing a GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from intelligent_rag.indexing.bm25 import BM25Retriever
from intelligent_rag.indexing.text_encoder import DenseRetriever
from intelligent_rag.indexing.visual_encoder import VisualRetriever, maxsim
from intelligent_rag.retrieval.fusion import FusionRetriever
from intelligent_rag.retrieval.reranker import RerankingRetriever
from intelligent_rag.schema import Element, ElementType

Image = pytest.importorskip("PIL.Image")


def _element(element_id, text="", element_type=ElementType.TEXT, image_path=None):
    return Element(
        element_id=element_id,
        doc_id="doc",
        page_number=1,
        element_type=element_type,
        reading_order=0,
        text=text,
        image_path=image_path,
    )


TEXT_ELEMENTS = [
    _element("a", "solar panel efficiency results"),
    _element("b", "solar energy policy overview"),
    _element("c", "wind turbine maintenance"),
]


class WordOverlapScorer:
    """Fake cross-encoder: scores a pair by how many query words the passage contains."""

    def predict(self, sentences, **kwargs):
        return np.array(
            [len(set(query.split()) & set(passage.split())) for query, passage in sentences],
            dtype=float,
        )


class ColourEncoder:
    """Fake ColQwen: an image becomes its mean RGB colour; a query names a colour."""

    COLOURS = {"red": [1.0, 0.0, 0.0], "green": [0.0, 1.0, 0.0], "blue": [0.0, 0.0, 1.0]}

    def __init__(self):
        self.images_encoded = 0

    def encode_images(self, images):
        self.images_encoded += len(images)
        vectors = []
        for image in images:
            mean = np.asarray(image, dtype=np.float32).reshape(-1, 3).mean(axis=0) / 255
            vectors.append(mean[None, :])  # one vector per image, shape (1, 3)
        return vectors

    def encode_queries(self, queries):
        return [
            np.array([self.COLOURS[word] for word in q.split() if word in self.COLOURS])
            for q in queries
        ]


@pytest.fixture
def image_elements(tmp_path):
    elements = []
    for name, rgb in {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}.items():
        relative = f"images/{name}.png"
        (tmp_path / "images").mkdir(exist_ok=True)
        Image.new("RGB", (8, 8), rgb).save(tmp_path / relative)
        elements.append(
            _element(f"fig_{name}", element_type=ElementType.FIGURE, image_path=relative)
        )
    return elements


def test_maxsim_sums_best_match_per_query_token():
    query = np.array([[1.0, 0.0], [0.0, 1.0]])
    passage = np.array([[0.9, 0.1], [0.2, 0.5]])
    # Token 1 best matches 0.9, token 2 best matches 0.5.
    assert maxsim(query, passage) == pytest.approx(1.4)


def test_reranker_reorders_first_stage_results():
    reranker = RerankingRetriever(BM25Retriever(), WordOverlapScorer(), top_n=3)
    reranker.index(TEXT_ELEMENTS)
    results = reranker.search("solar panel efficiency", top_k=2)
    assert [r.element_id for r in results] == ["a", "b"]
    assert reranker.name == "bm25+rerank"


def test_reranker_records_candidate_counts():
    reranker = RerankingRetriever(BM25Retriever(), WordOverlapScorer(), top_n=2)
    reranker.index(TEXT_ELEMENTS)
    reranker.search("solar", top_k=1)
    reranker.search("wind", top_k=1)
    assert reranker.candidate_counts == [2, 2]


def test_reranker_respects_allowed_ids():
    reranker = RerankingRetriever(BM25Retriever(), WordOverlapScorer(), top_n=3)
    reranker.index(TEXT_ELEMENTS)
    results = reranker.search("solar", top_k=3, allowed_ids={"b", "c"})
    assert {r.element_id for r in results} <= {"b", "c"}


def test_visual_retriever_finds_matching_image(tmp_path, image_elements):
    retriever = VisualRetriever(ColourEncoder(), model_name="fake", image_root=tmp_path)
    retriever.index(TEXT_ELEMENTS + image_elements)
    assert retriever.search("show the blue chart", top_k=1)[0].element_id == "fig_blue"


def test_visual_retriever_never_returns_text(tmp_path, image_elements):
    retriever = VisualRetriever(ColourEncoder(), model_name="fake", image_root=tmp_path)
    retriever.index(TEXT_ELEMENTS + image_elements)
    assert retriever.search("red", top_k=5, allowed_ids={"a", "b"}) == []


def test_visual_cache_round_trip(tmp_path, image_elements):
    first = VisualRetriever(ColourEncoder(), "fake", tmp_path, cache_dir=tmp_path / "cache")
    first.index(image_elements)

    encoder = ColourEncoder()
    second = VisualRetriever(encoder, "fake", tmp_path, cache_dir=tmp_path / "cache")
    second.index(image_elements)

    assert encoder.images_encoded == 0  # everything came from the cache
    assert second.build_seconds == first.build_seconds
    assert second.search("green", top_k=1)[0].element_id == "fig_green"


def test_missing_images_are_skipped(tmp_path, image_elements):
    (tmp_path / "images" / "red.png").unlink()
    retriever = VisualRetriever(ColourEncoder(), model_name="fake", image_root=tmp_path)
    retriever.index(image_elements)
    ids = {r.element_id for r in retriever.search("red green blue", top_k=5)}
    assert ids == {"fig_green", "fig_blue"}


def test_indexing_cost_survives_cache_and_fusion(tmp_path):
    class Encoder:
        def encode(self, sentences, **kwargs):
            return np.ones((len(sentences), 4)) / 2

    dense = DenseRetriever(Encoder(), "fake", cache_dir=tmp_path)
    dense.index(TEXT_ELEMENTS)
    original_seconds = dense.build_seconds

    reloaded = DenseRetriever(Encoder(), "fake", cache_dir=tmp_path)
    reloaded.index(TEXT_ELEMENTS)
    assert reloaded.build_seconds == original_seconds

    metadata_files = list((tmp_path / "embeddings").glob("*.json"))
    assert json.loads(metadata_files[0].read_text())["build_seconds"] == original_seconds

    fusion = FusionRetriever([BM25Retriever(), reloaded])
    fusion.index(TEXT_ELEMENTS)
    reranked = RerankingRetriever(fusion, WordOverlapScorer())
    assert set(reranked.indexing_cost()) == {"bm25", "dense"}


def test_visual_cache_name_keeps_dotted_model_name(tmp_path, image_elements):
    retriever = VisualRetriever(
        ColourEncoder(), "vidore/colqwen2.5-v0.2", tmp_path, cache_dir=tmp_path / "cache"
    )
    retriever.index(image_elements)
    names = sorted(p.name for p in (tmp_path / "cache" / "visual").iterdir())
    assert len(names) == 2
    assert all(name.startswith("vidore__colqwen2.5-v0.2_") for name in names)
    assert {Path(name).suffix for name in names} == {".npy", ".json"}
