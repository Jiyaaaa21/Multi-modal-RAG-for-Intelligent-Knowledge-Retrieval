"""Slot fusion (baseline B5): reserve candidate places for ColQwen images.

Plain RRF fusion with ColQwen (B4v) found images but pushed needed text out of
the top results. Slot fusion avoids that competition: the text hybrid keeps
its full candidate list, and ColQwen's best images are added on top as extra
candidates. The reranker then orders the combined list.

This is the simple fix a reviewer would suggest, so the proposed method must
beat it, not just plain fusion.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from intelligent_rag.retrieval.base import Retriever, ScoredElement
from intelligent_rag.schema import Element


class SlotFusionRetriever(Retriever):
    """Primary results first, then up to ``num_slots`` new results from the secondary retriever.

    Returns more than ``top_k`` results when slots are filled, so it is meant
    to feed a reranker, which makes the final cut.
    """

    def __init__(self, primary: Retriever, secondary: Retriever, num_slots: int) -> None:
        self.primary = primary
        self.secondary = secondary
        self.num_slots = num_slots
        self.name = f"{primary.name}+{secondary.name}_slots"

    def index(self, elements: Sequence[Element]) -> None:
        self.primary.index(elements)
        self.secondary.index(elements)

    def search(
        self,
        query: str,
        top_k: int,
        allowed_ids: Collection[str] | None = None,
    ) -> list[ScoredElement]:
        primary = [
            ScoredElement(r.element_id, r.score, source="primary", source_rank=rank)
            for rank, r in enumerate(self.primary.search(query, top_k, allowed_ids), start=1)
        ]
        taken = {r.element_id for r in primary}

        # Ask for extra in case some images are already among the primary results.
        secondary = self.secondary.search(query, self.num_slots * 2, allowed_ids)
        slots: list[ScoredElement] = []
        for rank, result in enumerate(secondary, start=1):
            if len(slots) == self.num_slots:
                break
            if result.element_id not in taken:
                slots.append(
                    ScoredElement(result.element_id, 0.0, source="visual", source_rank=rank)
                )
        return primary + slots

    def indexing_cost(self) -> dict[str, float | None]:
        return {**self.primary.indexing_cost(), **self.secondary.indexing_cost()}
