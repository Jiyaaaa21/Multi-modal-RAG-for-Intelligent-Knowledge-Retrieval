"""Run a retriever over a benchmark and score every query.

Per-query results are kept, not just averages. They feed the significance
tests, the breakdowns by question type, and the error analysis.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Sequence
from statistics import mean
from typing import Any

import numpy as np
from tqdm import tqdm

from intelligent_rag.evaluation.datasets.base import Benchmark, SearchSetting
from intelligent_rag.evaluation.evidence_metrics import (
    full_evidence_recall_at_k,
    modality_recall_at_k,
)
from intelligent_rag.evaluation.retrieval_metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from intelligent_rag.retrieval.base import Retriever

logger = logging.getLogger(__name__)

DEFAULT_K_VALUES = (1, 3, 5, 10)


def evaluate_retriever(
    retriever: Retriever,
    benchmark: Benchmark,
    setting: SearchSetting,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Index the benchmark corpus, run every query, and return per-query and summary results."""
    queries = benchmark.queries[:limit] if limit else benchmark.queries
    max_k = max(k_values)

    logger.info("Indexing %d elements with %s", len(benchmark.elements), retriever.name)
    started = time.perf_counter()
    retriever.index(list(benchmark.elements.values()))
    indexing_seconds = time.perf_counter() - started

    per_query: list[dict[str, Any]] = []
    for query in tqdm(queries, desc=f"{retriever.name} [{setting.value}]"):
        allowed_ids = benchmark.search_space(query, setting)

        query_started = time.perf_counter()
        results = retriever.search(query.question, top_k=max_k, allowed_ids=allowed_ids)
        latency_ms = (time.perf_counter() - query_started) * 1000

        ranked_ids = [result.element_id for result in results]
        per_query.append(
            _score_query(ranked_ids, query.gold_ids, k_values, benchmark)
            | {
                "query_id": query.query_id,
                "question_type": query.metadata.get("question_type"),
                "num_gold": len(query.gold_ids),
                "search_space_size": len(allowed_ids),
                "latency_ms": latency_ms,
                "ranked_ids": ranked_ids,
                "gold_ids": sorted(query.gold_ids),
            }
        )

    summary = _summarise(per_query, k_values)
    summary.update(
        {
            "retriever": retriever.name,
            "benchmark": benchmark.name,
            "setting": setting.value,
            "num_queries": len(per_query),
            "indexing_seconds": round(indexing_seconds, 2),  # this run, cache loads included
            "index_build_seconds": retriever.indexing_cost(),  # real compute, from caches too
        }
    )
    counts = getattr(retriever, "candidate_counts", None)
    if counts:
        summary["mean_candidates_reranked"] = round(mean(counts), 2)
    return per_query, summary


def _score_query(
    ranked_ids: list[str],
    gold_ids: frozenset[str],
    k_values: Sequence[int],
    benchmark: Benchmark,
) -> dict[str, Any]:
    scores: dict[str, Any] = {
        "mrr": reciprocal_rank(ranked_ids, gold_ids),
        "ndcg@10": ndcg_at_k(ranked_ids, gold_ids, 10),
    }
    for k in k_values:
        scores[f"recall@{k}"] = recall_at_k(ranked_ids, gold_ids, k)
        scores[f"precision@{k}"] = precision_at_k(ranked_ids, gold_ids, k)
        scores[f"hit@{k}"] = hit_at_k(ranked_ids, gold_ids, k)
        scores[f"full_evidence@{k}"] = full_evidence_recall_at_k(ranked_ids, gold_ids, k)
        by_modality = modality_recall_at_k(ranked_ids, gold_ids, k, benchmark.elements)
        scores[f"text_recall@{k}"] = by_modality["text"]
        scores[f"visual_recall@{k}"] = by_modality["visual"]
    return scores


def _summarise(per_query: list[dict[str, Any]], k_values: Sequence[int]) -> dict[str, Any]:
    """Average every metric. Modality recall skips queries with no gold of that kind."""
    metric_names = ["mrr", "ndcg@10"] + [
        f"{metric}@{k}"
        for k in k_values
        for metric in (
            "recall",
            "precision",
            "hit",
            "full_evidence",
            "text_recall",
            "visual_recall",
        )
    ]

    summary: dict[str, Any] = {"metrics": {}}
    for name in metric_names:
        values = [row[name] for row in per_query if row[name] is not None]
        summary["metrics"][name] = round(mean(values), 4) if values else None

    latencies = [row["latency_ms"] for row in per_query]
    summary["latency_ms"] = {
        "mean": round(mean(latencies), 2),
        "p95": round(float(np.percentile(latencies, 95)), 2),
    }

    by_type: dict[str, list[float]] = defaultdict(list)
    for row in per_query:
        by_type[str(row["question_type"])].append(row["full_evidence@5"])
    summary["full_evidence@5_by_question_type"] = {
        name: {"mean": round(mean(values), 4), "count": len(values)}
        for name, values in sorted(by_type.items())
    }
    return summary
