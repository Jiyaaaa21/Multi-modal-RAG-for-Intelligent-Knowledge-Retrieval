"""Shared types for evaluation benchmarks.

Every benchmark loader returns a ``Benchmark``: a corpus of Elements plus
queries with gold evidence ids. Retrievers and metrics only see these types,
so the same experiment code runs on MMDocRAG, ViDoRe or REAL-MM-RAG.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from intelligent_rag.schema import Element


class SearchSetting(str, Enum):
    """Which elements a query is allowed to retrieve from."""

    CANDIDATES = "candidates"  # only the benchmark's own candidate list
    DOCUMENT = "document"  # every element of the query's document


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    question: str
    doc_id: str
    gold_ids: frozenset[str]
    candidate_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Benchmark:
    name: str
    queries: list[EvalQuery]
    elements: dict[str, Element]  # element_id -> Element
    _by_doc: dict[str, list[str]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        by_doc: dict[str, list[str]] = defaultdict(list)
        for element in self.elements.values():
            by_doc[element.doc_id].append(element.element_id)
        self._by_doc = dict(by_doc)

    def search_space(self, query: EvalQuery, setting: SearchSetting) -> list[str]:
        """Element ids the query may retrieve from under the given setting."""
        if setting is SearchSetting.CANDIDATES:
            return list(query.candidate_ids)
        return list(self._by_doc.get(query.doc_id, []))

    def describe(self) -> dict[str, Any]:
        sizes = [len(ids) for ids in self._by_doc.values()]
        return {
            "benchmark": self.name,
            "queries": len(self.queries),
            "documents": len(self._by_doc),
            "elements": len(self.elements),
            "mean_elements_per_document": round(sum(sizes) / max(len(sizes), 1), 1),
        }
