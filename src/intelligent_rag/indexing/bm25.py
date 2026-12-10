"""BM25 keyword retrieval (baseline B1).

BM25 matches exact words, which makes it strong for names, numbers and
domain terms that dense encoders sometimes blur. It is also the cheapest
baseline, so every other method has to beat it to justify its cost.
"""

from __future__ import annotations

import re
import time
from collections.abc import Collection, Sequence

from rank_bm25 import BM25Okapi

from intelligent_rag.retrieval.base import Retriever, ScoredElement, top_k_from_scores
from intelligent_rag.schema import Element

_TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Kept deliberately simple and language-neutral."""
    return _TOKEN_PATTERN.findall(text.lower())


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._bm25: BM25Okapi | None = None
        self._element_ids: list[str] = []
        self._position: dict[str, int] = {}

    def index(self, elements: Sequence[Element]) -> None:
        if not elements:
            raise ValueError("Cannot build a BM25 index from zero elements")

        # An empty token list breaks BM25's length normalisation, so empty
        # elements get a placeholder token that no query will match.
        started = time.perf_counter()
        corpus = [tokenize(element.text) or ["<empty>"] for element in elements]
        self._bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)
        self.build_seconds = time.perf_counter() - started
        self._element_ids = [element.element_id for element in elements]
        self._position = {element_id: i for i, element_id in enumerate(self._element_ids)}

    def search(
        self,
        query: str,
        top_k: int,
        allowed_ids: Collection[str] | None = None,
    ) -> list[ScoredElement]:
        if self._bm25 is None:
            raise RuntimeError("Call index() before search()")

        query_tokens = tokenize(query)
        if allowed_ids is None:
            return top_k_from_scores(self._element_ids, self._bm25.get_scores(query_tokens), top_k)

        candidate_ids = [i for i in allowed_ids if i in self._position]
        positions = [self._position[i] for i in candidate_ids]
        scores = self._bm25.get_batch_scores(query_tokens, positions)
        return top_k_from_scores(candidate_ids, scores, top_k)
