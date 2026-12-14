"""Check whether missing evidence sits near what a retriever already found.

Usage:
    python scripts/analyze_headroom.py results/b4_hybrid/mmdocrag-evaluation-20_document
    python scripts/analyze_headroom.py <run_dir> --top-k 5 --seeds 3 --window 1

Writes headroom.json into the run folder and prints a short report.
See src/intelligent_rag/evaluation/headroom.py for what each number means.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from intelligent_rag.config import PROJECT_ROOT
from intelligent_rag.evaluation.datasets.mmdocrag import load_mmdocrag
from intelligent_rag.evaluation.headroom import CATEGORIES, HeadroomSettings, analyze_headroom

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "benchmarks" / "mmdocrag"


def main() -> int:
    parser = argparse.ArgumentParser(description="Headroom analysis for structural expansion.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    split = "dev" if summary.get("split") == "dev" else "evaluation"
    benchmark = load_mmdocrag(args.data_dir, split=split)

    with (args.run_dir / "per_query.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]

    settings = HeadroomSettings(top_k=args.top_k, num_seeds=args.seeds, window=args.window)
    report = analyze_headroom(rows, benchmark, settings)
    (args.run_dir / "headroom.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_report(report, args.run_dir)
    return 0


def _print_report(report: dict, run_dir: Path) -> None:
    s = report["settings"]
    print(f"\n{run_dir}")
    print(
        f"Seeds = top {s['num_seeds']}, complete = all gold in top {s['top_k']}, "
        f"near = within {s['window']} blocks"
    )
    print(f"Incomplete queries: {report['incomplete_queries']} of {report['queries']}\n")

    header = f"{'where the missing item is':<26}" + "".join(
        f"{g:>10}" for g in ("all", "text", "visual")
    )
    print(header + f"{'chance':>10}{'lift':>8}")
    for category in CATEGORIES:
        shares = "".join(
            f"{report['missing_items'][g][category]:>10.1%}" for g in ("all", "text", "visual")
        )
        chance = report["chance_share"].get(category, 0.0)
        lift = report["lift"][category]
        print(f"{category:<26}{shares}{chance:>10.1%}{(lift or 0):>8.2f}")
    counts = "".join(
        f"{report['missing_items'][g]['count']:>10}" for g in ("all", "text", "visual")
    )
    print(f"{'(number of missing items)':<26}{counts}")

    oracle = report["oracle_recovery"]
    pool = report["same_page_pool_size"]
    print("\nUpper bound on incomplete queries a perfect expansion could complete:")
    print(f"  same page only:          {oracle['same_page_only']:.1%}")
    print(f"  same or adjacent page:   {oracle['same_or_adjacent_page']:.1%}")
    print(f"Extra candidates on seed pages per query: mean {pool['mean']}, median {pool['median']}")


if __name__ == "__main__":
    sys.exit(main())
