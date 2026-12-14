"""Cross-encoder reranking (the final stage of baseline B4).

First-stage retrievers score the query and each element separately, which is
fast but coarse. A cross-encoder reads the query and the element together,
so it judges relevance much better, but it is too slow to run on everything.
The usual compromise, used here: retrieve a short list cheaply, then rerank
only that list.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Sequence
from typing import Protocol

import numpy as np

from intelligent_rag.retrieval.base import Retriever, ScoredElement, top_k_from_scores
from intelligent_rag.runtime import resolve_device
from intelligent_rag.schema import Element

logger = logging.getLogger(__name__)


class PairScorer(Protocol):
    """Scores (query, passage) pairs; matches sentence-transformers' CrossEncoder.predict."""

    def predict(self, sentences: list[tuple[str, str]], **kwargs) -> np.ndarray: ...


def load_cross_encoder(
    model_name: str,
    device: str = "auto",
    max_length: int = 512,
    half_precision: bool = True,
) -> PairScorer:
    from sentence_transformers import CrossEncoder

    device = resolve_device(device)
    scorer = CrossEncoder(model_name, device=device, max_length=max_length)
    if half_precision and device == "cuda":
        # float16 roughly halves reranking time on a T4 without changing rankings in practice.
        scorer.model.half()
    precision = "float16" if half_precision and device == "cuda" else "float32"
    logger.info("Loaded reranker %s on %s (%s)", model_name, device, precision)
    return scorer


class RerankingRetriever(Retriever):
    """Wraps any retriever and reorders its candidates with a cross-encoder.

    It asks the base retriever for ``top_n`` results and scores everything that
    comes back. Candidate generators (visual slots, graph expansion) may return
    more than ``top_n``; those extra candidates are reranked too.
    """

    def __init__(
        self,
        base: Retriever,
        scorer: PairScorer,
        top_n: int = 30,
        batch_size: int = 32,
    ) -> None:
        self.base = base
        self.scorer = scorer
        self.top_n = top_n
        self.batch_size = batch_size
        self.name = f"{base.name}+rerank"
        self._texts: dict[str, str] = {}
        # How many candidates each query sent to the cross-encoder. Lets
        # experiments compare methods at the same reranking budget.
        self.candidate_counts: list[int] = []

    def index(self, elements: Sequence[Element]) -> None:
        self.base.index(elements)
        self._texts = {element.element_id: element.text for element in elements}

    def search(
        self,
        query: str,
        top_k: int,
        allowed_ids: Collection[str] | None = None,
    ) -> list[ScoredElement]:
        candidates = self.base.search(query, max(self.top_n, top_k), allowed_ids)
        if not candidates:
            return []

        candidate_ids = [candidate.element_id for candidate in candidates]
        self.candidate_counts.append(len(candidate_ids))
        pairs = [(query, self._texts.get(element_id, "")) for element_id in candidate_ids]
        scores = self.scorer.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return top_k_from_scores(candidate_ids, np.asarray(scores).ravel(), top_k)

    def indexing_cost(self) -> dict[str, float | None]:
        # Reranking happens at query time, so it adds nothing to indexing cost.
        return self.base.indexing_cost()
