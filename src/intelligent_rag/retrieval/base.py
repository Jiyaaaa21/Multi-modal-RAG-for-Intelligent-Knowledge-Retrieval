"""The interface every retriever follows.

Baselines (BM25, dense, visual) and the proposed method all implement the
same two methods, so the experiment runner treats them identically. That way,
when two runs are compared, the retriever is the only thing that changed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from intelligent_rag.schema import Element


@dataclass(frozen=True)
class ScoredElement:
    """An element id with its retrieval score. Higher scores rank first.

    ``source`` and ``source_rank`` record which stage added a result and its
    rank there, e.g. ("visual", 2) for ColQwen's second image. Graph expansion
    uses them to pick seeds from each source fairly.
    """

    element_id: str
    score: float
    source: str = ""
    source_rank: int | None = None


class Retriever(ABC):
    """Indexes elements once, then answers many queries."""

    name: str = "retriever"

    # Seconds of real compute spent building the index. When an index comes
    # from a cache, retrievers report the original build time, not load time,
    # so cost comparisons (RQ3) stay honest across repeated runs.
    build_seconds: float | None = None

    @abstractmethod
    def index(self, elements: Sequence[Element]) -> None:
        """Build the index. Calling it again replaces the previous index."""

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int,
        allowed_ids: Collection[str] | None = None,
    ) -> list[ScoredElement]:
        """Return up to ``top_k`` results, best first.

        ``allowed_ids`` limits the search to a subset of the index, for
        example one document's elements, or a benchmark's candidate list.
        """

    def indexing_cost(self) -> dict[str, float | None]:
        """Build time per component. Composite retrievers merge their parts."""
        return {self.name: self.build_seconds}


def top_k_from_scores(
    element_ids: Sequence[str],
    scores: Sequence[float],
    top_k: int,
) -> list[ScoredElement]:
    """Sort ids by score and keep the best ``top_k``. Ties keep index order."""
    ranked = sorted(zip(element_ids, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [ScoredElement(element_id, float(score)) for element_id, score in ranked[:top_k]]
