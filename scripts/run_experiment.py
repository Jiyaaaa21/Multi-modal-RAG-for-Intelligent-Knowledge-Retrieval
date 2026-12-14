"""Run one retrieval experiment on MMDocRAG and save the results.

Usage:
    python scripts/run_experiment.py --experiment b1_bm25 --download
    python scripts/run_experiment.py --experiment b2_dense --setting candidates
    python scripts/run_experiment.py --experiment b4a_hybrid_rrf --split dev --limit 200
    python scripts/run_experiment.py --experiment b3_colqwen --image-root /content/mmdocrag
    python scripts/run_experiment.py --experiment elg --split dev --limit 500 \
        --set graph.num_seeds=3 --name elg_seeds3

Results go to results/<experiment>/<benchmark>_<setting>/:
    summary.json      averaged metrics, latency, breakdown by question type
    per_query.jsonl   one line per query, for significance tests and error analysis
    config.json       the exact settings used, so the run can be repeated
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from intelligent_rag.config import PROJECT_ROOT, load_config, parse_overrides
from intelligent_rag.evaluation.datasets.base import SearchSetting
from intelligent_rag.evaluation.datasets.mmdocrag import download_mmdocrag, load_mmdocrag
from intelligent_rag.evaluation.runner import evaluate_retriever
from intelligent_rag.retrieval.pipeline import build_retriever
from intelligent_rag.runtime import configure_logging

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "benchmarks" / "mmdocrag"
HEADLINE_METRICS = ("recall@5", "full_evidence@5", "mrr", "ndcg@10", "visual_recall@5")


def main() -> int:
    args = _parse_args()
    configure_logging()

    overrides = parse_overrides(args.set)
    if args.name:
        overrides["experiment_name"] = args.name
    config = load_config(args.experiment, overrides=overrides or None)
    if args.download:
        download_mmdocrag(args.data_dir)

    benchmark = load_mmdocrag(args.data_dir, split=args.split, num_quotes=args.num_quotes)
    retriever = build_retriever(config, image_root=args.image_root or args.data_dir)
    setting = SearchSetting(args.setting)

    per_query, summary = evaluate_retriever(retriever, benchmark, setting, limit=args.limit)
    summary["experiment"] = config.experiment_name
    summary["split"] = args.split
    summary["limit"] = args.limit

    run_dir = (
        config.paths.results_dir / config.experiment_name / f"{benchmark.name}_{setting.value}"
    )
    _save_run(run_dir, per_query, summary, config.model_dump_json(indent=2))
    _print_headline(summary, run_dir)
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a retrieval experiment on MMDocRAG.")
    parser.add_argument("--experiment", required=True, help="Config name, e.g. b1_bm25.")
    parser.add_argument("--split", default="evaluation", choices=["dev", "evaluation"])
    parser.add_argument("--num-quotes", type=int, default=20, choices=[15, 20])
    parser.add_argument(
        "--setting",
        default=SearchSetting.DOCUMENT.value,
        choices=[s.value for s in SearchSetting],
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--image-root",
        type=Path,
        help="Folder containing MMDocRAG's images/ folder. Defaults to --data-dir.",
    )
    parser.add_argument("--limit", type=int, help="Only run the first N queries (for testing).")
    parser.add_argument("--download", action="store_true", help="Download data if missing.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a setting, e.g. --set graph.num_seeds=3 (repeatable).",
    )
    parser.add_argument("--name", help="Save results under this name instead of the config's.")
    return parser.parse_args()


def _save_run(run_dir: Path, per_query: list[dict], summary: dict, config_json: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(config_json, encoding="utf-8")
    with (run_dir / "per_query.jsonl").open("w", encoding="utf-8") as handle:
        for row in per_query:
            handle.write(json.dumps(row) + "\n")


def _print_headline(summary: dict, run_dir: Path) -> None:
    print(f"\n{summary['experiment']} | {summary['benchmark']} | {summary['setting']}")
    print(f"{summary['num_queries']} queries, mean latency {summary['latency_ms']['mean']} ms")
    print(f"Index build time (s): {summary['index_build_seconds']}")
    if "mean_candidates_reranked" in summary:
        print(f"Candidates reranked per query: {summary['mean_candidates_reranked']}")
    for name in HEADLINE_METRICS:
        print(f"  {name:<18} {summary['metrics'][name]}")
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    sys.exit(main())
