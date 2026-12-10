"""Standard ranking metrics for a single query, with binary relevance.

Each function takes the ranked ids (best first) and the set of gold ids, and
returns a value in [0, 1]. Averaging over queries happens in the runner, so
per-query values stay available for significance tests and error analysis.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence


def recall_at_k(ranked_ids: Sequence[str], gold_ids: Collection[str], k: int) -> float:
    """Share of gold items found in the top k."""
    if not gold_ids:
        return 0.0
    hits = sum(1 for element_id in ranked_ids[:k] if element_id in gold_ids)
    return hits / len(gold_ids)


def precision_at_k(ranked_ids: Sequence[str], gold_ids: Collection[str], k: int) -> float:
    """Share of the top k that is gold. Divides by k even if fewer results came back."""
    hits = sum(1 for element_id in ranked_ids[:k] if element_id in gold_ids)
    return hits / k


def hit_at_k(ranked_ids: Sequence[str], gold_ids: Collection[str], k: int) -> float:
    """1 if at least one gold item is in the top k, else 0."""
    return float(any(element_id in gold_ids for element_id in ranked_ids[:k]))


def reciprocal_rank(ranked_ids: Sequence[str], gold_ids: Collection[str]) -> float:
    """1 / rank of the first gold item, or 0 if none was retrieved. Averaged, this is MRR."""
    for rank, element_id in enumerate(ranked_ids, start=1):
        if element_id in gold_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], gold_ids: Collection[str], k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance."""
    if not gold_ids:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, element_id in enumerate(ranked_ids[:k], start=1)
        if element_id in gold_ids
    )
    ideal_hits = min(len(gold_ids), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal_dcg
