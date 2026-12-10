"""Test whether run B beats run A, metric by metric, with a paired bootstrap.

Usage:
    python scripts/compare_runs.py \
        results/b1_bm25/mmdocrag-evaluation-20_document \
        results/b4a_hybrid_rrf/mmdocrag-evaluation-20_document

Only queries present in both runs are compared, matched by query id. For
metrics that do not apply to every query (visual_recall is empty when a
question has no image evidence), those queries are left out of that row.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from intelligent_rag.evaluation.stats import paired_bootstrap

DEFAULT_METRICS = ("recall@5", "full_evidence@5", "full_evidence@10", "mrr", "ndcg@10")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two experiment runs.")
    parser.add_argument("run_a", type=Path, help="Baseline run folder.")
    parser.add_argument("run_b", type=Path, help="Run expected to be better.")
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    args = parser.parse_args()

    rows_a = _load(args.run_a)
    rows_b = _load(args.run_b)
    shared = sorted(rows_a.keys() & rows_b.keys())
    if not shared:
        print("The two runs share no query ids.")
        return 1

    print(f"A: {args.run_a}\nB: {args.run_b}\n{len(shared)} shared queries\n")
    print(f"{'metric':<18}{'A':>8}{'B':>8}{'B-A':>9}   {'95% CI':<19}{'p':>7}{'n':>6}")
    for metric in args.metrics:
        usable = [
            q
            for q in shared
            if rows_a[q].get(metric) is not None and rows_b[q].get(metric) is not None
        ]
        if not usable:
            print(f"{metric:<18}  no queries have this metric in both runs")
            continue
        result = paired_bootstrap(
            [rows_a[q][metric] for q in usable],
            [rows_b[q][metric] for q in usable],
        )
        marker = " *" if result.significant else ""
        ci = f"[{result.ci_low:+.4f}, {result.ci_high:+.4f}]"
        print(
            f"{metric:<18}{result.mean_a:>8.4f}{result.mean_b:>8.4f}"
            f"{result.difference:>+9.4f}   {ci:<19}{result.p_value:>7.4f}{len(usable):>6}{marker}"
        )
    print("\n* p < 0.05 (one-sided: B better than A)")
    return 0


def _load(run_dir: Path) -> dict[str, dict]:
    path = run_dir / "per_query.jsonl"
    with path.open(encoding="utf-8") as handle:
        return {row["query_id"]: row for row in map(json.loads, handle)}


if __name__ == "__main__":
    sys.exit(main())
