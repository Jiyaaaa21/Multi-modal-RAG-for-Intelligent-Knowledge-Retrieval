"""Hybrid retrieval with reciprocal rank fusion (the fusion stage of B4).

RRF combines rankings using only positions, not raw scores. BM25 scores and
cosine similarities live on different scales, so mixing the raw numbers would
need tuning; ranks need none. For an element d:

    RRF(d) = sum over retrievers r of 1 / (k + rank_r(d))

where rank starts at 1 and k (60 by convention) softens the gap between the
very top ranks. (Cormack et al., SIGIR 2009.)
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence

from intelligent_rag.retrieval.base import Retriever, ScoredElement
from intelligent_rag.schema import Element


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredElement]],
    k: int = 60,
    top_k: int | None = None,
) -> list[ScoredElement]:
    """Fuse several best-first rankings into one."""
    fused: dict[str, float] = defaultdict(float)
    first_seen: dict[str, int] = {}

    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            fused[result.element_id] += 1.0 / (k + rank)
            first_seen.setdefault(result.element_id, len(first_seen))

    # Break score ties by first appearance, so results are deterministic.
    ordered = sorted(fused, key=lambda element_id: (-fused[element_id], first_seen[element_id]))
    if top_k is not None:
        ordered = ordered[:top_k]
    return [ScoredElement(element_id, fused[element_id]) for element_id in ordered]


class FusionRetriever(Retriever):
    """Runs several retrievers and fuses their rankings with RRF."""

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        rrf_k: int = 60,
        candidates_per_retriever: int = 50,
    ) -> None:
        if len(retrievers) < 2:
            raise ValueError("Fusion needs at least two retrievers")
        self.retrievers = list(retrievers)
        self.rrf_k = rrf_k
        self.candidates_per_retriever = candidates_per_retriever
        self.name = "+".join(retriever.name for retriever in self.retrievers)

    def index(self, elements: Sequence[Element]) -> None:
        for retriever in self.retrievers:
            retriever.index(elements)

    def search(
        self,
        query: str,
        top_k: int,
        allowed_ids: Collection[str] | None = None,
    ) -> list[ScoredElement]:
        rankings = [
            retriever.search(query, self.candidates_per_retriever, allowed_ids)
            for retriever in self.retrievers
        ]
        return reciprocal_rank_fusion(rankings, k=self.rrf_k, top_k=top_k)

    def indexing_cost(self) -> dict[str, float | None]:
        cost: dict[str, float | None] = {}
        for retriever in self.retrievers:
            cost.update(retriever.indexing_cost())
        return cost
