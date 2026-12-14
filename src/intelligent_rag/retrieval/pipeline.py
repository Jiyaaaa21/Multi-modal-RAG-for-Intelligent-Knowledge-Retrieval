"""Build the retriever an experiment config asks for.

This is the only place that maps config names ("bm25", "dense", "colqwen")
to classes, so adding a retriever later means one new branch here.

The stages always run in the same order; each one is optional:

    first-stage retrievers -> RRF fusion (if more than one)
        -> visual slots (retrieval.visual_slots > 0)
        -> graph expansion (graph.enabled)
        -> reranker (retrieval.use_reranker)

Visual slots and graph expansion add candidates beyond top_k, so they need
the reranker to make the final cut.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from intelligent_rag.config import AppConfig
from intelligent_rag.indexing.bm25 import BM25Retriever
from intelligent_rag.retrieval.base import Retriever
from intelligent_rag.retrieval.fusion import FusionRetriever

AVAILABLE_RETRIEVERS = ("bm25", "dense", "colqwen")


def build_retriever(config: AppConfig, image_root: Path | None = None) -> Retriever:
    """Create the retriever described by ``config.retrieval``.

    ``image_root`` is the folder that element image paths are relative to.
    Only the visual retriever needs it.
    """
    adds_candidates = config.retrieval.visual_slots > 0 or config.graph.enabled
    if adds_candidates and not config.retrieval.use_reranker:
        raise ValueError(
            "visual_slots and graph expansion add extra candidates, so they need "
            "retrieval.use_reranker: true to choose among them"
        )

    names = config.retrieval.retrievers
    if not names:
        raise ValueError("retrieval.retrievers must list at least one retriever")

    retrievers = [_build_single(name, config, image_root) for name in names]
    if len(retrievers) == 1:
        retriever = retrievers[0]
    else:
        retriever = FusionRetriever(
            retrievers,
            rrf_k=config.retrieval.rrf_k,
            candidates_per_retriever=config.retrieval.candidates_per_retriever,
        )

    if config.retrieval.visual_slots > 0:
        from intelligent_rag.retrieval.slots import SlotFusionRetriever

        visual = _build_single("colqwen", config, image_root)
        retriever = SlotFusionRetriever(retriever, visual, config.retrieval.visual_slots)

    if config.graph.enabled:
        retriever = _with_graph(retriever, config)

    if config.retrieval.use_reranker:
        retriever = _with_reranker(retriever, config)
    return retriever


def _with_graph(retriever: Retriever, config: AppConfig) -> Retriever:
    from intelligent_rag.graph.builder import build_graph
    from intelligent_rag.graph.expansion import GraphExpansionRetriever

    graph = config.graph
    factory = partial(
        build_graph,
        edge_types=graph.edge_types,
        edge_weights=graph.edge_weights,
        near_window=graph.near_window,
        far_factor=graph.far_factor,
    )
    return GraphExpansionRetriever(
        retriever,
        factory,
        num_seeds=graph.num_seeds,
        min_score=graph.min_score,
        max_expansion=graph.max_expansion,
    )


def _build_single(name: str, config: AppConfig, image_root: Path | None) -> Retriever:
    # Model libraries are imported inside each branch, so a BM25-only run
    # does not need torch, and a text-only run does not need colpali-engine.
    models = config.models

    if name == "bm25":
        return BM25Retriever()

    if name == "dense":
        from intelligent_rag.indexing.text_encoder import DenseRetriever, load_sentence_encoder

        return DenseRetriever(
            encoder=load_sentence_encoder(models.text_encoder, models.device),
            model_name=models.text_encoder,
            query_prefix=models.text_query_prefix,
            batch_size=models.batch_size,
            cache_dir=config.paths.cache_dir,
        )

    if name == "colqwen":
        if image_root is None:
            raise ValueError("The colqwen retriever needs image_root (where the images are)")
        from intelligent_rag.indexing.visual_encoder import ColQwenEncoder, VisualRetriever

        return VisualRetriever(
            encoder=ColQwenEncoder(models.visual_encoder, models.device, models.visual_max_tokens),
            model_name=models.visual_encoder,
            image_root=image_root,
            batch_size=models.visual_batch_size,
            cache_dir=config.paths.cache_dir,
        )

    raise ValueError(f"Unknown retriever '{name}'. Available: {', '.join(AVAILABLE_RETRIEVERS)}")


def _with_reranker(retriever: Retriever, config: AppConfig) -> Retriever:
    from intelligent_rag.retrieval.reranker import RerankingRetriever, load_cross_encoder

    scorer = load_cross_encoder(
        config.models.reranker,
        config.models.device,
        max_length=config.models.reranker_max_length,
        half_precision=config.models.reranker_fp16,
    )
    return RerankingRetriever(
        retriever,
        scorer,
        top_n=config.retrieval.rerank_top_n,
        batch_size=config.models.batch_size,
    )
