"""Build the retriever an experiment config asks for.

This is the only place that maps config names ("bm25", "dense") to classes,
so adding a retriever later means one new branch here and nothing else.
"""

from __future__ import annotations

from intelligent_rag.config import AppConfig
from intelligent_rag.indexing.bm25 import BM25Retriever
from intelligent_rag.indexing.text_encoder import DenseRetriever, load_sentence_encoder
from intelligent_rag.retrieval.base import Retriever
from intelligent_rag.retrieval.fusion import FusionRetriever

AVAILABLE_RETRIEVERS = ("bm25", "dense")


def build_retriever(config: AppConfig) -> Retriever:
    """Create the single or fused retriever described by ``config.retrieval``."""
    if config.retrieval.use_reranker:
        raise NotImplementedError(
            "The reranker arrives in step 3b. Set retrieval.use_reranker: false for now."
        )
    if config.graph.enabled:
        raise NotImplementedError("Graph expansion arrives in step 4.")

    names = config.retrieval.retrievers
    if not names:
        raise ValueError("retrieval.retrievers must list at least one retriever")

    retrievers = [_build_single(name, config) for name in names]
    if len(retrievers) == 1:
        return retrievers[0]

    return FusionRetriever(
        retrievers,
        rrf_k=config.retrieval.rrf_k,
        candidates_per_retriever=config.retrieval.candidates_per_retriever,
    )


def _build_single(name: str, config: AppConfig) -> Retriever:
    if name == "bm25":
        return BM25Retriever()

    if name == "dense":
        encoder = load_sentence_encoder(config.models.text_encoder, config.models.device)
        return DenseRetriever(
            encoder=encoder,
            model_name=config.models.text_encoder,
            query_prefix=config.models.text_query_prefix,
            batch_size=config.models.batch_size,
            cache_dir=config.paths.cache_dir,
        )

    raise ValueError(f"Unknown retriever '{name}'. Available: {', '.join(AVAILABLE_RETRIEVERS)}")
