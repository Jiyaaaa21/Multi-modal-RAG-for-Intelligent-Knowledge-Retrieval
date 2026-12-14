"""Headroom analysis: could following structural links recover missing evidence?

For every query where a retriever failed to get all gold evidence into its
top k, we look at each missing gold element and ask where it sits relative to
the retriever's top seeds (the best-ranked results, from which a graph would
expand):

    same_page_near   same page as a seed, within ``window`` blocks in reading order
    same_page_far    same page as a seed, but further away
    adjacent_page    on the page just before or after a seed's page
    elsewhere        none of the above

A high share near the seeds only matters if it beats chance, because seeds
cover some pages of every document anyway. So the same categories are also
computed for every element the retriever did NOT return. The ratio between
the two shares ("lift") says whether missing evidence really clusters around
what was found.

Finally, "oracle recovery" counts queries whose missing evidence all lies on
a seed's page (or a neighbouring page). That is an upper bound: a perfect
one-hop page expansion could complete at most these queries.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import mean, median
from typing import Any

from intelligent_rag.evaluation.datasets.base import Benchmark, SearchSetting
from intelligent_rag.schema import Element, ElementType

CATEGORIES = ("same_page_near", "same_page_far", "adjacent_page", "elsewhere")
VISUAL_TYPES = {ElementType.FIGURE, ElementType.TABLE}


@dataclass(frozen=True)
class HeadroomSettings:
    top_k: int = 10  # completeness is judged on the top k
    num_seeds: int = 5  # how many top results a graph would expand from
    window: int = 2  # "near" means within this many blocks in reading order


def classify(element: Element, seeds: Sequence[Element], window: int) -> str:
    """Where ``element`` sits relative to the closest seed."""
    same_page = [s for s in seeds if s.page_number == element.page_number]
    if same_page:
        distance = min(abs(s.reading_order - element.reading_order) for s in same_page)
        return "same_page_near" if distance <= window else "same_page_far"
    if any(abs(s.page_number - element.page_number) == 1 for s in seeds):
        return "adjacent_page"
    return "elsewhere"


def analyze_headroom(
    per_query: Iterable[dict[str, Any]],
    benchmark: Benchmark,
    settings: HeadroomSettings | None = None,
) -> dict[str, Any]:
    settings = settings or HeadroomSettings()
    queries_by_id = {query.query_id: query for query in benchmark.queries}
    elements = benchmark.elements

    total_queries = 0
    missing_counts: dict[str, Counter] = {"all": Counter(), "text": Counter(), "visual": Counter()}
    chance_shares: list[dict[str, float]] = []
    page_pool_sizes: list[int] = []
    recoverable_same_page = 0
    recoverable_one_hop = 0
    incomplete = 0

    for row in per_query:
        total_queries += 1
        query = queries_by_id[row["query_id"]]
        retrieved = row["ranked_ids"][: settings.top_k]
        retrieved_set = set(retrieved)
        missing = [i for i in query.gold_ids if i not in retrieved_set]
        if not missing:
            continue
        incomplete += 1

        seeds = [elements[i] for i in retrieved[: settings.num_seeds]]
        categories = []
        for element_id in missing:
            element = elements[element_id]
            category = classify(element, seeds, settings.window)
            categories.append(category)
            modality = "visual" if element.element_type in VISUAL_TYPES else "text"
            missing_counts["all"][category] += 1
            missing_counts[modality][category] += 1

        if all(c.startswith("same_page") for c in categories):
            recoverable_same_page += 1
        if all(c != "elsewhere" for c in categories):
            recoverable_one_hop += 1

        # Chance baseline: where do all the other unretrieved elements of this document sit?
        others = [
            elements[i]
            for i in benchmark.search_space(query, SearchSetting.DOCUMENT)
            if i not in retrieved_set
        ]
        other_categories = Counter(classify(e, seeds, settings.window) for e in others)
        if others:
            chance_shares.append({c: other_categories[c] / len(others) for c in CATEGORIES})
        page_pool_sizes.append(
            other_categories["same_page_near"] + other_categories["same_page_far"]
        )

    return {
        "settings": settings.__dict__,
        "queries": total_queries,
        "incomplete_queries": incomplete,
        "missing_items": _shares(missing_counts),
        "chance_share": {c: round(mean(s[c] for s in chance_shares), 4) for c in CATEGORIES}
        if chance_shares
        else {},
        "lift": _lift(missing_counts["all"], chance_shares),
        "oracle_recovery": {
            "same_page_only": _fraction(recoverable_same_page, incomplete),
            "same_or_adjacent_page": _fraction(recoverable_one_hop, incomplete),
        },
        "same_page_pool_size": {
            "mean": round(mean(page_pool_sizes), 2) if page_pool_sizes else 0,
            "median": median(page_pool_sizes) if page_pool_sizes else 0,
        },
    }


def _shares(counts: dict[str, Counter]) -> dict[str, dict[str, Any]]:
    result = {}
    for group, counter in counts.items():
        total = sum(counter.values())
        result[group] = {
            "count": total,
            **{c: _fraction(counter[c], total) for c in CATEGORIES},
        }
    return result


def _lift(missing: Counter, chance_shares: list[dict[str, float]]) -> dict[str, float | None]:
    total = sum(missing.values())
    lift: dict[str, float | None] = {}
    for category in CATEGORIES:
        chance = mean(s[category] for s in chance_shares) if chance_shares else 0.0
        observed = missing[category] / total if total else 0.0
        lift[category] = round(observed / chance, 2) if chance > 0 else None
    return lift


def _fraction(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0
