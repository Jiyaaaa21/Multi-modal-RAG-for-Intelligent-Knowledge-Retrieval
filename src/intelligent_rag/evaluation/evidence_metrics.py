"""Evidence-level metrics: did retrieval find all the evidence an answer needs?

Standard recall gives partial credit: finding 2 of 3 gold quotes scores 0.67.
For multi-evidence questions that can hide failures, because the answer may
be impossible without the missing quote. Full-evidence recall gives credit
only when every gold item is retrieved, which is the property our method
targets (RQ1).

Citation accuracy needs generated answers, so it arrives with generation in
step 5.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from intelligent_rag.schema import Element, ElementType


def full_evidence_recall_at_k(
    ranked_ids: Sequence[str],
    gold_ids: Collection[str],
    k: int,
) -> float:
    """1 if every gold item is in the top k, else 0."""
    if not gold_ids:
        return 0.0
    top = set(ranked_ids[:k])
    return float(all(element_id in top for element_id in gold_ids))


def modality_recall_at_k(
    ranked_ids: Sequence[str],
    gold_ids: Collection[str],
    k: int,
    elements: Mapping[str, Element],
) -> dict[str, float | None]:
    """Recall@k split into text gold and visual (figure/table) gold.

    A value is None when the query has no gold of that kind, so it can be
    left out of the average instead of counting as zero. This shows whether
    a method helps cross-modal evidence or only text.
    """
    groups: dict[str, list[str]] = {"text": [], "visual": []}
    for element_id in gold_ids:
        element_type = elements[element_id].element_type
        is_visual = element_type in {ElementType.FIGURE, ElementType.TABLE}
        groups["visual" if is_visual else "text"].append(element_id)

    top = set(ranked_ids[:k])
    return {
        name: (sum(1 for i in ids if i in top) / len(ids) if ids else None)
        for name, ids in groups.items()
    }
