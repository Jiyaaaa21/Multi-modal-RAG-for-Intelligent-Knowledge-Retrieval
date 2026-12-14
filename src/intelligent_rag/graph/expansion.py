"""Evidence-link expansion: the proposed method.

Idea: missing evidence tends to sit next to evidence we already found (the
headroom analysis showed this). So after first-stage retrieval, we follow
structural links from the most confident results and add the linked elements
as extra candidates. The reranker then decides what is actually relevant:
structure proposes, the reranker decides.

Scoring, for a candidate v linked to seeds u:

    score(v) = max over seeds u of  weight(u, v) / rank(u)

weight(u, v) is the link weight from the graph, and rank(u) is the seed's
rank within its own source (text results and ColQwen images each start at 1).
Dividing by rank makes links from more confident seeds count more, so the
gate ``score(v) >= min_score`` is the "confidence-aware" part.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Sequence

from intelligent_rag.graph.builder import EvidenceGraph
from intelligent_rag.retrieval.base import Retriever, ScoredElement
from intelligent_rag.schema import Element


class GraphExpansionRetriever(Retriever):
    """Adds graph neighbours of the top results to the candidate list.

    Returns more than ``top_k`` results when it expands, so it is meant to feed
    a reranker, which makes the final cut.
    """

    def __init__(
        self,
        base: Retriever,
        graph_factory: Callable[[Sequence[Element]], EvidenceGraph],
        num_seeds: int = 5,
        min_score: float = 0.1,
        max_expansion: int = 15,
    ) -> None:
        self.base = base
        self.graph_factory = graph_factory
        self.num_seeds = num_seeds
        self.min_score = min_score
        self.max_expansion = max_expansion
        self.name = f"{base.name}+graph"
        self.graph: EvidenceGraph | None = None

    def index(self, elements: Sequence[Element]) -> None:
        self.base.index(elements)
        started = time.perf_counter()
        self.graph = self.graph_factory(elements)
        self.build_seconds = time.perf_counter() - started

    def search(
        self,
        query: str,
        top_k: int,
        allowed_ids: Collection[str] | None = None,
    ) -> list[ScoredElement]:
        if self.graph is None:
            raise RuntimeError("Call index() before search()")

        candidates = self.base.search(query, top_k, allowed_ids)
        expansions = self.expand(candidates, allowed_ids)
        return candidates + expansions

    def expand(
        self,
        candidates: Sequence[ScoredElement],
        allowed_ids: Collection[str] | None = None,
    ) -> list[ScoredElement]:
        """Score linked elements that are not candidates yet, and keep the best."""
        present = {c.element_id for c in candidates}
        allowed = set(allowed_ids) if allowed_ids is not None else None
        best: dict[str, float] = {}

        for overall_rank, seed in enumerate(candidates, start=1):
            rank = seed.source_rank or overall_rank
            if rank > self.num_seeds:
                continue
            for neighbor in self.graph.neighbors(seed.element_id):
                target = neighbor.element_id
                if target in present or (allowed is not None and target not in allowed):
                    continue
                score = neighbor.weight / rank
                if score >= self.min_score and score > best.get(target, 0.0):
                    best[target] = score

        ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)
        return [
            ScoredElement(element_id, score, source="graph", source_rank=position)
            for position, (element_id, score) in enumerate(ranked[: self.max_expansion], start=1)
        ]

    def indexing_cost(self) -> dict[str, float | None]:
        return {**self.base.indexing_cost(), "graph": self.build_seconds}
