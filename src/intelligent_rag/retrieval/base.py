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
    """An element id with its retrieval score. Higher scores rank first."""

    element_id: str
    score: float


class Retriever(ABC):
    """Indexes elements once, then answers many queries."""

    name: str = "retriever"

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


def top_k_from_scores(
    element_ids: Sequence[str],
    scores: Sequence[float],
    top_k: int,
) -> list[ScoredElement]:
    """Sort ids by score and keep the best ``top_k``. Ties keep index order."""
    ranked = sorted(zip(element_ids, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [ScoredElement(element_id, float(score)) for element_id, score in ranked[:top_k]]
