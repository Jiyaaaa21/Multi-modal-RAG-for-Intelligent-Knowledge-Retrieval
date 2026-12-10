"""Build the retriever an experiment config asks for.

This is the only place that maps config names ("bm25", "dense", "colqwen")
to classes, so adding a retriever later means one new branch here.

The stages always run in the same order:

    first-stage retrievers -> RRF fusion (if more than one) -> reranker (if enabled)
"""

from __future__ import annotations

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
    if config.graph.enabled:
        raise NotImplementedError("Graph expansion arrives in step 4.")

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

    if config.retrieval.use_reranker:
        retriever = _with_reranker(retriever, config)
    return retriever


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
    )
    return RerankingRetriever(
        retriever,
        scorer,
        top_n=config.retrieval.rerank_top_n,
        batch_size=config.models.batch_size,
    )
